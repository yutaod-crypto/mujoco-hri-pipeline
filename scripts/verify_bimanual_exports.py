"""Check stored clocks, contact coverage and three-camera data independently."""
import argparse,gzip,hashlib,json
from pathlib import Path
import h5py,numpy as np


def verify(episode):
 p=Path(episode);report=json.loads((p/'report.json').read_text());manifest=json.loads((p/'review_manifest.json').read_text());checks={}
 with h5py.File(p/'trajectory.h5') as f:
  t=f['time'][:];terminal=float(f['terminal_time'][()]);checks['state_clock_50hz']=bool(np.allclose(t,np.arange(len(t))*.02,atol=1e-8,rtol=0));checks['command_count']=len(json.loads((p/'actions.json').read_text()))==len(t);checks['terminal_clock']=abs(terminal-len(t)*.02)<1e-8
 count=0;clock_error=0.;bad_contacts=0
 with gzip.open(p/'physics_audit.jsonl.gz','rt') as f:
  for line in f:
   r=json.loads(line);clock_error=max(clock_error,abs(r['contact_state_time']-count*.001),abs(r['time']-(count+1)*.001));count+=1;bad_contacts+=len(r['plate']['forbidden_contacts'])
 checks['complete_1khz_contact_clock']=count==round(terminal*1000) and clock_error<1e-8;checks['no_forbidden_contacts']=bad_contacts==0
 camera_rows={}
 with h5py.File(p/'robot_cameras.h5') as f:
  indices=f['state_index'][:];ct=f['time'][:];checks['camera_clock_10hz']=bool(np.array_equal(indices,np.arange(0,len(t),5)) and np.array_equal(ct,t[indices]) and np.allclose(np.diff(ct),.1,atol=1e-8,rtol=0))
  for name in ('robot_head','left_wrist','right_wrist'):
   g=f[name];shape=g['rgb'].shape;depth=g['depth_m'][:];seg=g['segmentation'][:];T=g['T_world_from_camera_optical'][:];rot=T[:,:3,:3]
   valid=shape==(len(ct),240,320,3) and np.isfinite(depth).all() and (depth>=0).all() and seg.shape==(len(ct),240,320,2) and np.isfinite(T).all() and np.allclose(rot.transpose(0,2,1)@rot,np.eye(3),atol=1e-6) and np.allclose(np.linalg.det(rot),1,atol=1e-6)
   checks[name+'_complete_rgbd_seg_calibration']=bool(valid);camera_rows[name]=dict(frames=len(ct),resolution=[320,240],first_time_s=float(ct[0]),last_time_s=float(ct[-1]))
 checks['manifest_hashes']=all(hashlib.sha256((p/n).read_bytes()).hexdigest()==h for n,h in manifest['artifact_sha256'].items())
 if (p/'presentation.json').exists() and json.loads((p/'presentation.json').read_text()).get('mode')=='render_only':
  from audit_food_presentation import verify as verify_food
  checks['food_visual_bindings']=verify_food(p)['passed']
 result=dict(passed=all(checks.values()),checks=checks,commands=len(t),physics_contact_rows=count,maximum_clock_error_s=clock_error,cameras=camera_rows,contact_timestamp_note='contact_state_time identifies force-evaluation geometry; time identifies interval-end integrated velocity. The parent timestamps apply to nested plate measurements too.',full_task_success=False)
 (p/'data_quality.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2));return result

if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('episode');a=parser.parse_args();raise SystemExit(0 if verify(a.episode)['passed'] else 1)
