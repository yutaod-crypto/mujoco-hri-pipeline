from types import SimpleNamespace
import mujoco
import numpy as np
import pytest
from hri_benchmark.swept_workspace import SweptHumanClearance,combine_access
from hri_benchmark.workspace_occupancy import ClearanceGate


def model():
    m=mujoco.MjModel.from_xml_string('''<mujoco><worldbody>
    <body name="human_forearm" mocap="true" pos="0 0 1"><geom type="box" size=".2 .02 .02"/></body>
    <body name="utensil_guest1" mocap="true" pos="0 2 1"><geom type="capsule" size=".01 .1"/></body>
    <body name="left_arm"><joint name="waist_yaw_joint"/><geom type="sphere" size=".05"/>
    <body name="left_palm" pos=".3 0 .5"><joint name="arm"/><geom type="sphere" size=".05"/>
    <body name="left_thumb"><joint name="finger"/><geom type="sphere" size=".02"/></body></body></body>
    <body name="dish_returned_plate" pos="0 0 1"><freejoint/><geom type="cylinder" size=".1 .01"/></body>
    </worldbody></mujoco>''');d=mujoco.MjData(m);mujoco.mj_forward(m,d)
    return m,d


def test_path_interior_blocks_when_endpoint_regions_are_clear_and_tool_counts():
    m,d=model();cells=[dict(phase='carry',robot_body='left_palm',lower=[-.6,-.04,.95],upper=[.6,.04,1.05])]
    g=SweptHumanClearance(m,cells,margin=.0)
    assert g.observe(d)['occupied']
    assert not g.human.observe(d,[.5,-.04,.95],[.6,.04,1.05],margin=0)['occupied']
    d.mocap_pos[0,1]=1;d.mocap_pos[1,1]=0;mujoco.mj_forward(m,d)
    assert g.observe(d)['blockers'][0]['body']=='utensil_guest1'
    d.mocap_pos[1,1]=2;mujoco.mj_forward(m,d);assert not g.observe(d)['occupied']
    with pytest.raises(ValueError):g.observe(d,['uncompiled_phase'])


def test_compile_copies_state_and_includes_carried_object_and_both_arms():
    m,d=model();env=SimpleNamespace(model=m,data=d,arm={'left':{'qa':m.joint('arm').qposadr}},hand={'left':SimpleNamespace(qa=m.joint('finger').qposadr)},geom_categories=['robot' if m.body(int(b)).name.startswith('left_') else 'other' for b in m.geom_bodyid])
    before={k:getattr(d,k).copy() for k in ('qpos','qvel','ctrl','mocap_pos','mocap_quat')}
    rows=[dict(phase='carry',arms={'left':[a]},hands={'left':[.1]},waist_yaw_rad=.1,object_position=[x,0,1],object_yaw_deg=0)for x,a in [(-.5,-.4),(.5,.4)]]
    g=SweptHumanClearance.compile(env,rows)
    assert any(c['robot_body']=='dish_returned_plate' for c in g.cells)
    assert any(c['robot_body']=='left_arm' for c in g.cells)
    assert g.observe(d)['occupied'] and len(g.path_sha256)==64
    for k,v in before.items():np.testing.assert_array_equal(v,getattr(d,k))


def test_combined_gate_rejects_mismatched_or_missing_clock_and_no_path():
    a=dict(time_s=1.,occupied=False,blockers=[]);b=dict(time_s=.98,occupied=False,blockers=[])
    combined=combine_access(a,b);assert combined['occupied']
    assert not ClearanceGate().update(combined,1.)['allowed']
    m,d=model()
    with pytest.raises(ValueError):SweptHumanClearance(m,[])


def test_full_state_sweep_includes_root_translation_and_preserves_live_state():
    m = mujoco.MjModel.from_xml_string('''<mujoco><worldbody>
      <body name="pelvis" pos="0 0 1"><freejoint/><geom type="sphere" size=".05"/>
        <body name="left_arm" pos=".1 0 0"><geom type="sphere" size=".02"/></body>
      </body>
      <body name="human_forearm" mocap="true" pos=".6 0 1">
        <geom type="box" size=".05 .02 .02"/></body>
      <body name="dish_returned_plate" pos="0 2 1"><freejoint/>
        <geom type="cylinder" size=".1 .01"/></body>
      </worldbody></mujoco>''')
    d = mujoco.MjData(m); mujoco.mj_forward(m, d)
    before = d.qpos.copy(); states = np.tile(before, (2, 1))
    states[1, 0] += .5
    sweep = SweptHumanClearance.compile_states(m, states, ['turn', 'turn'], margin=0)
    assert sweep.observe(d)['occupied']
    stationary = SweptHumanClearance.compile_states(m, states[:1], ['turn'], margin=0)
    assert not stationary.observe(d)['occupied']
    np.testing.assert_array_equal(before, d.qpos)
    with pytest.raises(ValueError):
        SweptHumanClearance.compile_states(m, states, ['turn'])


def test_explicit_tracked_bodies_do_not_require_g1_or_plate_names():
    m=mujoco.MjModel.from_xml_string('''<mujoco><worldbody>
      <body name="mobile_tool" pos="0 0 1"><freejoint/><geom size=".05"/></body>
      <body name="parcel" pos="0 .2 1"><freejoint/><geom type="box" size=".03 .03 .03"/></body>
      <body name="human_forearm" mocap="true" pos=".5 0 1"><geom size=".04"/></body>
      </worldbody></mujoco>''')
    d=mujoco.MjData(m);mujoco.mj_forward(m,d);states=np.tile(d.qpos,(2,1));states[1,0]=.5
    sweep=SweptHumanClearance.compile_states(m,states,['carry']*2,
        tracked_body_ids={m.body('mobile_tool').id,m.body('parcel').id})
    assert {c['robot_body']for c in sweep.cells}=={'mobile_tool','parcel'}
    assert sweep.observe(d)['occupied']
