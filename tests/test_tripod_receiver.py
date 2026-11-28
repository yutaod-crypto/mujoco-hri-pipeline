"""A commanded third finger must articulate independently and survive input replay."""
import copy
import json
import sys
from types import SimpleNamespace
import numpy as np
import pytest
from hri_benchmark.scene import ROOT
sys.path.insert(0,str(ROOT/'scripts'))
from receiving_hand import ReceivingHand


def spec():
    s=json.loads((ROOT/'configs/fork_receiver.json').read_text())
    s['grasp_fingers']=[1,2,3]
    s['normal_force_targets_n']=[3.,3.4,.6]
    s['fit']['finger_parameters'] += [.8,.7,.5,.1]
    s['open_parameters'] += [.4,.55,.4,0.]
    return s


def test_middle_articulation_does_not_move_the_thumb_index_or_arm():
    h=ReceivingHand(spec());x=h.open.copy();a,_=h.fk(h.angles(x,1.))
    x[12:16]=[.8,.7,.5,.1];b,_=h.fk(h.angles(x,1.))
    for name in ['wrist.L','finger1-3.L','finger2-3.L','finger4-3.L','finger5-3.L']:
        np.testing.assert_allclose(a[name],b[name],atol=1e-12)
    assert np.linalg.norm(a['finger3-3.L']-b['finger3-3.L'])>.01


def test_third_finger_command_roundtrips_through_recorded_inputs():
    s=spec();h=ReceivingHand(s);h.before=h.open.copy();h.target=np.array(s['fit']['finger_parameters']);h.command_time=4.;h.active=True
    replay=ReceivingHand(copy.deepcopy(s));replay.set_inputs(None,SimpleNamespace(time=4.),json.loads(json.dumps(h.inputs())))
    p,r=h.pose(4.02);pr,rr=replay.pose(4.02)
    for name in h.names:
        np.testing.assert_allclose(p[name],pr[name],atol=1e-12)
        np.testing.assert_allclose(r[name],rr[name],atol=1e-12)


def test_tripod_requires_a_separate_force_target():
    s=spec();s['normal_force_targets_n']=[3.,3.4]
    with pytest.raises(ValueError,match='force target'):ReceivingHand(s)


def test_held_pose_reports_current_contact_force_instead_of_old_force():
    import mujoco
    m=mujoco.MjModel.from_xml_string('''<mujoco><worldbody>
      <geom name="human_finger1-3.L_collision" type="plane" size="1 1 .1"/>
      <body name="fork" pos="0 0 .0099"><freejoint/><geom type="box" size=".01 .01 .01" mass=".04"/></body>
    </worldbody></mujoco>''')
    d=mujoco.MjData(m);mujoco.mj_forward(m,d)
    h=ReceivingHand(spec());h.last_forces=[9.,9.,9.];h.active=False;h.update(m,d)
    assert 0<h.last_forces[0]<1
    assert h.last_forces[1:]==[0.,0.]
    d.qpos[2]=.2;d.time=.02;mujoco.mj_forward(m,d);h.update(m,d)
    assert h.last_forces==[0.,0.,0.]
