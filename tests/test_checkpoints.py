import json,sys
from pathlib import Path
import mujoco,numpy as np,pytest
from hri_benchmark.checkpoints import save_checkpoint,restore_checkpoint,digest
from hri_benchmark.bimanual_plate import JointPlateSequence,measure
ROOT=Path(__file__).resolve().parents[1]
P=ROOT/'assets/generated/templates/plate_verified'
sys.path.insert(0,str(ROOT/'scripts'))
from h103_bimanual_trial import setup


def make():
 e,_=setup(P,True,True);return e,JointPlateSequence(json.loads((P/'turn_plan.json').read_text()))


def state(e):
 spec=mujoco.mjtState.mjSTATE_INTEGRATION;a=np.zeros(mujoco.mj_stateSize(e.model,spec));mujoco.mj_getState(e.model,e.data,a,spec);return a


def test_checkpoint_matches_uninterrupted_commands_and_physics(tmp_path):
 e,p=make();other,op=make()
 for i in range(2):
  cmd=p.command(e,measure(e),dict(time_s=e.data.time,occupied=True,blockers=[]));cmd['left']['hand'][0]+=.2;e.step(cmd)
 assert np.linalg.norm(e.hand['left'].velocity)>0
 p.evidence.update(True,float(e.data.time));p.gate.update(dict(time_s=e.data.time,occupied=False,blockers=[]),float(e.data.time))
 save_checkpoint(tmp_path/'saved',e,p,dict(purpose='round-trip equivalence test'))
 restore_checkpoint(tmp_path/'saved',other,op)
 np.testing.assert_array_equal(state(e),state(other));assert digest(vars(p))==digest(vars(op))
 for _ in range(3):
  commands=[]
  for env,policy in ((e,p),(other,op)):
   cmd=policy.command(env,measure(env),dict(time_s=float(env.data.time),occupied=True,blockers=[]));commands.append(cmd);env.step(cmd)
  assert digest(commands[0])==digest(commands[1]);np.testing.assert_allclose(state(e),state(other),atol=1e-12,rtol=0)
  np.testing.assert_allclose(e.hand['left'].velocity,other.hand['left'].velocity,atol=1e-12,rtol=0)
 assert digest(e.contact_meter.summary())==digest(other.contact_meter.summary())


def test_changed_plan_rejected_before_mutation(tmp_path):
 e,p=make();save_checkpoint(tmp_path/'saved',e,p,{});p.plan['phases'][0]['duration']+=.1;before=state(e)
 with pytest.raises(ValueError,match='Changed trajectory'):restore_checkpoint(tmp_path/'saved',e,p)
 np.testing.assert_array_equal(before,state(e))


def test_changed_model_and_corrupt_file_rejected(tmp_path):
 e,p=make();save_checkpoint(tmp_path/'saved',e,p,{});m=e.model;original=m.body_mass[-1];m.body_mass[-1]+=.01
 with pytest.raises(ValueError,match='Changed model'):restore_checkpoint(tmp_path/'saved',e,p)
 m.body_mass[-1]=original;path=tmp_path/'saved/state.json';path.write_text(path.read_text()+' ')
 with pytest.raises(ValueError,match='Changed checkpoint'):restore_checkpoint(tmp_path/'saved',e,p)


def test_future_segment_edit_reuses_checkpoint_but_current_edit_does_not(tmp_path):
 from copy import deepcopy
 e,p=make();p.index=0;p.phase=p.plan['phases'][0]['name'];p.started=float(e.data.time)
 save_checkpoint(tmp_path/'saved',e,p,{})
 changed=deepcopy(p.plan);changed['phases'][1]['duration']+=.2;candidate=JointPlateSequence(changed)
 restore_checkpoint(tmp_path/'saved',e,candidate,allow_suffix_edit=True)
 assert candidate.plan['phases'][1]['duration']==changed['phases'][1]['duration']
 assert candidate.index==p.index and candidate.phase==p.phase
 changed=deepcopy(p.plan);changed['phases'][0]['duration']+=.2;candidate=JointPlateSequence(changed)
 with pytest.raises(ValueError,match='Changed trajectory'):restore_checkpoint(tmp_path/'saved',e,candidate,allow_suffix_edit=True)


def test_changed_human_configuration_rejected(tmp_path):
 e,p=make();save_checkpoint(tmp_path/'saved',e,p,{});e.shared_spec['checkpoint_test_changed_actor_timing']=True;before=state(e)
 with pytest.raises(ValueError,match='Changed scene or human motion'):restore_checkpoint(tmp_path/'saved',e,p)
 np.testing.assert_array_equal(before,state(e))
