"""Receiving cannot be triggered by time, hand closure, support or slip alone."""
from types import SimpleNamespace
from dataclasses import replace
import numpy as np
import pytest
from hri_benchmark.grasp_gate import GraspEvidence,GraspStartGate,ReceivingClock,PhysicalGraspMonitor

def evidence(t,**kw):
    e=GraspEvidence(t,True,True,False,True,(0.,0.,.15),(1.,0.,0.,0.))
    return replace(e,**kw)

@pytest.mark.parametrize('change',[{'lifted':False},{'opposing_finger_contacts':False},{'externally_supported':True},{'slow':False}])
def test_missing_prerequisite_never_starts_reach(change):
    gate=GraspStartGate();clock=ReceivingClock(SimpleNamespace(gate=gate))
    for t in np.arange(0,4,.02):
        assert not gate.update(evidence(float(t),**change))
        assert clock.sample(t)==(0.,'waiting_for_object_grasp')

def test_grasp_must_be_continuous_and_reach_follows_confirmation():
    gate=GraspStartGate();clock=ReceivingClock(SimpleNamespace(gate=gate))
    for t in np.arange(0,.20,.02):assert not gate.update(evidence(float(t)))
    assert not gate.update(evidence(.20,lifted=False))
    for t in np.arange(.22,.48,.02):gate.update(evidence(float(t)))
    assert gate.confirmed_at is None
    gate.update(evidence(.48));assert gate.confirmed_at==.48
    assert clock.sample(.48)[1]=='reaction_wait'
    assert clock.sample(.70)[1]=='reach'
    assert clock.sample(.70)[0]==pytest.approx(.02)

def test_duplicates_gaps_and_slip_cannot_fake_stable_hold():
    gate=GraspStartGate()
    for _ in range(20):assert not gate.update(evidence(0.))
    assert not gate.update(evidence(4.))
    for t in np.arange(4.02,4.4,.02):
        assert not gate.update(evidence(float(t),position_in_palm=(t-4,0.,.15)))
    with pytest.raises(ValueError):gate.update(evidence(1.))

def test_physical_scene_has_no_fork_or_valid_package_grasp():
    from hri_benchmark.workcell_env import WorkcellEnv
    from hri_benchmark.scene import ROOT
    env=WorkcellEnv(ROOT/'assets/generated/workcell_v1.xml',receive_object='package_0')
    before=env.data.mocap_pos.copy()
    for _ in range(20):env.step({'right':{'hand':'pinch'}})
    assert env.clock.sample(env.data.time)==(0.,'waiting_for_object_grasp')
    np.testing.assert_array_equal(env.data.mocap_pos,before)
    assert not env.grasp_monitor.gate.currently_held
    with pytest.raises(ValueError,match='No object body'):
        PhysicalGraspMonitor(env.model,env.data,'fork')

def test_receiving_robot_holds_and_never_releases_on_timer():
    from test_coordination import observation,Hand
    from hri_benchmark.coordination import CoordinatedPolicy
    planner=CoordinatedPolicy(observation(0.),Hand(),receiving=True)
    obs=observation(0.)
    for t in np.arange(0,5,.02):
        obs['time']=float(t);action,status=planner(obs)
        spec=action['right'];obs=observation(float(t),hand=spec['hand'],position=spec['position'])
    assert planner.hold_for_receiver
    assert not any(e.get('stage')=='release' for e in planner.events)
    obs['time']=5.;obs['bodies']['human_wrist.L']['position'][0]=.65
    action,status=planner(obs)
    assert status['command_phase']=='hold_for_receiver'
    assert action['right']['hand']=='pinch'
