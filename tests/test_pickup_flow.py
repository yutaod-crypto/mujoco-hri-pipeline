"""Pickup transitions require actual palm arrival and opposing physical contact."""
import sys
from types import SimpleNamespace
import pytest
from hri_benchmark.scene import ROOT
sys.path.insert(0,str(ROOT/'scripts'))
import fork_handover as runner


def setup(monkeypatch):
    force={'thumb':.8,'index':1.}
    env=SimpleNamespace(data=SimpleNamespace(time=2.5),model=SimpleNamespace(body=lambda name:SimpleNamespace(id=1)),hand={'right':SimpleNamespace(contacts=lambda *args:(force,[]))})
    obs={'bodies':{name:dict(position=[0.,0.,0.],linear_velocity_world=[0.,0.,0.],angular_velocity_world=[0.,0.,0.]) for name in ['fork','right_hand_C_MC']}}
    monkeypatch.setattr(runner,'contact_regions',lambda *args:dict(robot_neck_contacts_only=True))
    return runner.PickupFlow(),env,obs,force,dict(palm_position=[0.,0.,0.])


def test_closure_waits_for_measured_arrival_not_just_clock(monkeypatch):
    flow,env,obs,force,c=setup(monkeypatch)
    obs['bodies']['right_hand_C_MC']['position'][0]=.02
    flow.update(env,c,obs);assert flow.close_at is None
    obs['bodies']['right_hand_C_MC']['position'][0]=0.
    env.data.time=2.7;flow.update(env,c,obs)
    assert flow.close_at==2.7 and flow.phase=='close'


@pytest.mark.parametrize('thumb,index',[(0.,1.),(.8,0.),(.5,1.),(.8,.7)])
def test_lift_requires_both_fingers(monkeypatch,thumb,index):
    flow,env,obs,force,c=setup(monkeypatch);flow.update(env,c,obs)
    force.update(thumb=thumb,index=index)
    for t in [4.3,4.5,5.,6.]:env.data.time=t;flow.update(env,c,obs)
    assert flow.lift_at is None


def test_grip_loss_restarts_stability_clock(monkeypatch):
    flow,env,obs,force,c=setup(monkeypatch);flow.update(env,c,obs)
    env.data.time=4.3;flow.update(env,c,obs)
    env.data.time=4.4;force['thumb']=0.;flow.update(env,c,obs)
    env.data.time=4.42;force['thumb']=.8;flow.update(env,c,obs)
    env.data.time=4.52;flow.update(env,c,obs);assert flow.lift_at is None
    env.data.time=4.54;flow.update(env,c,obs);assert flow.lift_at==4.54
