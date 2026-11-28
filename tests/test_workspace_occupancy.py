"""Safety-relevant gate regressions and an actual collision-mesh observation."""
import mujoco
import numpy as np
from hri_benchmark.workspace_occupancy import ClearanceGate,HumanWorkspace


def observation(t,occupied=False):
 return {'time_s':t,'occupied':occupied}


def test_entry_requires_unbroken_current_clearance_and_reblocks_immediately():
 g=ClearanceGate(clear_duration=.06)
 assert not g.update(observation(0,True),0)['allowed']
 for t in (.02,.04,.06):assert not g.update(observation(t),t)['allowed']
 assert g.update(observation(.08),.08)['allowed']
 assert not g.update(observation(.10,True),.10)['allowed']
 for t in (.12,.14,.16):assert not g.update(observation(t),t)['allowed']
 assert g.update(observation(.18),.18)['allowed']


def test_stale_missing_repeated_and_reversed_time_fail_closed():
 for bad_time,observation_time in [(1.,1.),(.08,.04),(.06,.06),(.04,.04),(.08,.10)]:
  g=ClearanceGate(clear_duration=.04)
  for t in (0.,.02,.04,.06):g.update(observation(t),t)
  assert g.allowed
  assert not g.update(observation(observation_time),bad_time)['allowed']


def test_forearm_blocks_even_with_wrist_outside_and_moved_mesh_clears():
 # The wrist origin is outside the queried pickup column; the forearm mesh spans it.
 m=mujoco.MjModel.from_xml_string('''<mujoco><asset><mesh name="arm" vertex="-.4 -.02 -.02 -.4 -.02 .02 -.4 .02 -.02 -.4 .02 .02 0 -.02 -.02 0 -.02 .02 0 .02 -.02 0 .02 .02"/></asset><worldbody><body name="human_forearm" mocap="true" pos=".4 0 1"><geom type="mesh" mesh="arm"/></body></worldbody></mujoco>''')
 d=mujoco.MjData(m);mujoco.mj_forward(m,d);workspace=HumanWorkspace(m)
 a=workspace.observe(d,[-.05,-.05,.95],[.1,.05,1.05])
 assert a['occupied'] and a['blockers'][0]['body']=='human_forearm'
 assert d.xpos[m.body('human_forearm').id,0]>.1
 d.mocap_pos[0,1]=.4;mujoco.mj_forward(m,d)
 assert not workspace.observe(d,[-.05,-.05,.95],[.1,.05,1.05])['occupied']


def test_task_gate_never_confuses_clear_space_with_a_returned_plate():
 from hri_benchmark.workspace_occupancy import PlatePickupAdmission
 admission=PlatePickupAdmission(clear_duration=.04)
 action={'left':{'position':[.3,.3,1.]}}
 for name,returned,protected in [('blue',True,False),('purple',False,False),('active',True,True)]:
  for t in (0.,.02,.04):
   obs={'time':t,'task':{'objects':{name:{'pickup_access':observation(t),'returned_for_collection':returned,'protected_while_in_use':protected}}}}
   actual,status=admission.filter_start(obs,name,action)
  assert status['permitted']==(returned and not protected)
  assert bool(actual)==(returned and not protected)
  if actual:
   actual['left']['position'][0]=99
   assert action['left']['position'][0]==.3
  obs['time']=.06;obs['task']['objects'][name]['pickup_access']=observation(.06,True)
  actual,status=admission.filter_start(obs,name,action)
  assert not actual and not status['permitted']
