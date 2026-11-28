from types import SimpleNamespace
import json
import mujoco
import numpy as np
from hri_benchmark.scene import ROOT
from hri_benchmark.clearing_observation import ClearingObservation


def test_adapter_sums_distributed_support_and_does_not_change_simulation_state():
    # 128 contacts each carry less than .01 N, but together support the cup.
    pads=''.join(f'<geom name="pad_{i}" type="sphere" size=".003" pos="{.006*(i%16-7.5)} {.006*(i//16-3.5)} 0"/>'for i in range(128))
    xml=f'''<mujoco><option timestep=".001" integrator="implicitfast"/>
    <worldbody><geom name="fixture_dining_top" type="box" pos="0 0 -.05" size="2 1 .05"/>
    <geom name="fixture_cart_top" type="box" pos="3 0 -.05" size=".5 .5 .05"/>
    <body name="dish_returned_cup" pos="0 0 .004"><freejoint/><inertial mass=".08" pos="0 0 0" diaginertia=".0001 .0001 .0001"/>{pads}</body>
    <body name="dish_returned_plate" pos=".4 0 .011"><freejoint/><geom type="cylinder" size=".1 .01" mass=".1"/></body>
    <body name="dish_later_plate" pos=".8 0 .011"><freejoint/><geom type="cylinder" size=".1 .01" mass=".085"/></body>
    </worldbody></mujoco>'''
    m=mujoco.MjModel.from_xml_string(xml);d=mujoco.MjData(m)
    for _ in range(200):mujoco.mj_step(m,d)
    mujoco.mj_forward(m,d)
    categories=['fixture' if m.geom(g).name.startswith('fixture_') else 'object' for g in range(m.ngeom)]
    env=SimpleNamespace(model=m,data=d,geom_categories=categories,shared_spec={})
    observer=ClearingObservation(env,json.loads((ROOT/'tasks/h103_long_horizon_v1.json').read_text()))
    forces=[]
    for i,c in enumerate(d.contact):
        if m.body('dish_returned_cup').id not in m.geom_bodyid[[c.geom1,c.geom2]]:continue
        f=np.zeros(6);mujoco.mj_contactForce(m,d,i,f);forces.append(f[0])
    assert len(forces)==128 and max(forces)<.01 and sum(forces)>.7
    state={k:getattr(d,k).copy() for k in ('qpos','qvel','ctrl','mocap_pos','mocap_quat')}
    obs=observer.snapshot()
    assert obs['objects']['returned_cup']['supported_on_table']
    assert obs['objects']['returned_cup']['support_geoms']==['fixture_dining_top']
    assert not obs['path_access'] and not obs['forbidden_contacts']
    assert obs['robot_clear_of_collection_workspace']
    for k,v in state.items():np.testing.assert_array_equal(getattr(d,k),v)
