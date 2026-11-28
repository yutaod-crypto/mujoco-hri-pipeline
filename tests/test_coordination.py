"""Regression tests for interruptions, settling and simulation-time clocks."""
from types import SimpleNamespace
import numpy as np
import pytest
from hri_benchmark.coordination import CoordinatedPolicy,HumanClock

class Hand:
    qa=np.arange(22);jids=np.arange(22)
    model=SimpleNamespace(jnt_dofadr=np.arange(22))
    def preset(self,name):return np.full(22,{'open':0.,'pregrasp':.3,'pinch':.8}[name])

def observation(t,x=.82,hand='open',position=(.4,-.3,1.1),speed=0.):
    return dict(time=t,qpos=Hand().preset(hand),qvel=np.full(22,speed),bodies={
      'right_hand_C_MC':dict(position=list(position),quaternion_wxyz=[1.,0.,0.,0.],linear_velocity_world=[0.,0.,0.]),
      'human_wrist.L':dict(position=[x,0,1.],linear_velocity_world=[0.,0.,0.])})

def test_interruption_does_not_expire_stage_and_requires_recovery():
    p=CoordinatedPolicy(observation(0),Hand())
    for t in np.arange(0,.42,.02):p(observation(float(t),position=p.home))
    assert p.STAGES[p.index][0]=='approach'
    for t in np.arange(.42,9.,.02):
        action,status=p(observation(float(t),x=.65))
        assert status['command_phase']=='yield'
        assert p.STAGES[p.index][0]=='approach'
    assert p.active_time<.5
    for t in np.arange(9.,9.5,.02):action,status=p(observation(float(t)))
    assert status['command_phase']=='recover_approach'
    assert p.index==1
    for t in np.arange(9.5,10.5,.02):p(observation(float(t),hand='pregrasp',position=p.target))
    assert p.STAGES[p.index][0]=='pinch'
    assert [e['stage'] for e in p.events if e['event']=='stage_complete']==['settle','approach']

def test_time_alone_and_unsettled_fingers_do_not_complete_stage():
    p=CoordinatedPolicy(observation(0),Hand())
    for t in np.arange(0,3,.02):p(observation(float(t),speed=.8))
    assert p.index==0
    assert not any(e['event']=='stage_complete' for e in p.events)
    for t in np.arange(3,4,.02):p(observation(float(t),position=p.home))
    assert p.index==1

def test_human_private_pause_has_no_pose_jump_and_waits_use_sim_time():
    clock=HumanClock(start_delay=1.5,dwell_extension=2.)
    assert clock.sample(1.)==(0.,'waiting')
    assert clock.sample(4.5)==clock.sample(6.5)==(3.,'dwell')
    assert clock.sample(11.3)[1]=='rest'
    t=np.arange(0,13,.001);clips=np.array([clock.sample(x)[0] for x in t])
    assert np.min(np.diff(clips))>=0
    assert np.max(np.diff(clips))<.001000001
    assert clock.sample(6.)==clock.sample(6.)
    with pytest.raises(ValueError):HumanClock(dwell_extension=-1)

def test_repeated_observation_cannot_advance_dwell():
    p=CoordinatedPolicy(observation(0),Hand())
    for _ in range(100):p(observation(0))
    assert p.index==0 and p.ready_time==0
    with pytest.raises(ValueError):p(observation(-1))

def test_physics_clock_and_repeated_reads_keep_actor_velocity():
    import time
    from hri_benchmark.workcell_env import WorkcellEnv
    from hri_benchmark.scene import ROOT
    env=WorkcellEnv(ROOT/'assets/generated/workcell_v1.xml',control_dt=.01)
    env.observe();first=env.step({})
    assert env.tick==round(.01/env.model.opt.timestep)
    assert abs(first['time']-.01)<1e-12
    velocity=first['bodies']['human_wrist.L']['linear_velocity_world']
    time.sleep(.025)  # Wall-clock processing/rendering delay cannot advance physics.
    again=env.observe()
    assert again['time']==first['time']
    assert again['bodies']['human_wrist.L']['linear_velocity_world']==velocity
    assert np.linalg.norm(velocity)>0
    second=env.step({})
    assert abs(second['time']-.02)<1e-12
