"""Fresh issued-command replay using the episode's archived runtime."""
import argparse,hashlib,importlib.util,json,sys
from pathlib import Path
import h5py,numpy as np
ROOT=Path(__file__).resolve().parents[1]

def verify(episode):
 out=Path(episode).resolve();report=json.loads((out/'report.json').read_text())
 if not report['component_passed']:raise ValueError('Only passing components can be admitted')
 for name,digest in report['artifact_sha256'].items():
  if hashlib.sha256((out/name).read_bytes()).hexdigest()!=digest:raise ValueError('Changed artifact: '+name)
 source_hashes=json.loads((out/'source_sha256.json').read_text())
 for name,digest in source_hashes.items():
  if hashlib.sha256((out/'source'/name).read_bytes()).hexdigest()!=digest:raise ValueError('Changed archived runtime: '+name)
 sys.path.insert(0,str(out/'source/src'))
 import hri_benchmark.scene as scene
 scene.ROOT=ROOT # Resolve immutable asset/config references against their real root.
 spec=importlib.util.spec_from_file_location('archived_trial',out/'source/scripts/h103_bimanual_trial.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
 turn=report.get('command_mode')=='joint_plate_turn';env,_=module.setup(out,audit=False,**({'turn':True} if turn else {}));d=env.data;actions=json.loads((out/'actions.json').read_text());errors={k:0. for k in ('time','qpos','qvel','ctrl','mocap_pos','mocap_quat')}
 def compare(expected):
  for key,value in expected.items():
   error=float(np.max(np.abs(np.asarray(getattr(d,key))-np.asarray(value)),initial=0))
   if not np.isfinite(error):raise ValueError('Nonfinite replay error')
   errors[key]=max(errors[key],error)
 with h5py.File(out/'trajectory.h5') as f:
  if len(actions)!=len(f['time']):raise ValueError('Missing state/command pairs')
  for i,action in enumerate(actions):
   compare({k:f['ctrl_before_command' if k=='ctrl' else k][i] for k in errors});env.step(action)
   if i%100==0:print('Replay',round(d.time,2),'max error',max(errors.values()),flush=True)
  compare({k:f['terminal_'+k][()] for k in errors})
 result=dict(passed=max(errors.values())<1e-9,mode='fresh physics instance; issued controls; archived runtime; no state playback',commands=len(actions),physics_steps=env.tick,duration_s=float(d.time),maximum_errors=errors,artifact_sha256=report['artifact_sha256'],archived_runtime_verified=True,human_review='pending')
 (out/'replay_report.json').write_text(json.dumps(result,indent=2));print('REPLAY_RESULT',json.dumps(result),flush=True);return result

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('episode');a=p.parse_args();verify(a.episode)
