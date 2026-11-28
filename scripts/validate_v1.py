"""Meaningful schema, asset, camera and controller checks for the recorded v1 scene."""
import argparse,json,gzip,hashlib
from pathlib import Path
import numpy as np
import mujoco,h5py
from hri_benchmark.scene import ROOT
from hri_benchmark.workcell_env import WorkcellEnv
from hri_benchmark.hand_control import W01Controller
p=argparse.ArgumentParser();p.add_argument('episode');a=p.parse_args();out=Path(a.episode);env=WorkcellEnv(out/'scene.xml');m=env.model;checks={}
checks['no_object_welds']=m.neq==0;checks['actual_human_skin']=m.nskin==4 and m.nmocap==24;checks['robot_actuators']=m.nu==73
assets=[]
for path in [ROOT/'assets/vendor/makehuman/manifest.json',ROOT/'assets/vendor/manifest.json',ROOT/'assets/vendor/sharpa/firmware_manifest.json']:
 manifest=json.loads(path.read_text());entries=manifest.get('files',[])
 if 'g1' in manifest:
  entries=[dict(path=str(Path('assets/vendor')/vendor/rel),sha256=digest) for vendor,spec in manifest.items() for rel,digest in spec['files_sha256'].items()]
 if isinstance(entries,dict):entries=list(entries.values())
 for e in entries:
  file=ROOT/e['path'];assets.append(file.exists() and hashlib.sha256(file.read_bytes()).hexdigest()==e['sha256'])
checks['vendor_hashes']=all(assets);checks['checked_assets']=len(assets)
limits=[]
for side in ['left','right']:
 h=env.hand[side]
 for name in ['open','relaxed','pregrasp','pinch','tripod','power','precision_box','opposed_sphere']:
  q=h.preset(name);limits.append(np.isfinite(q).all() and np.all(q>=h.low) and np.all(q<=h.high) and np.max(np.abs(q-h.clip(q,q)))<1e-9)
checks['all_presets_respect_limits']=bool(all(limits))
with gzip.open(out/'oracle_observations.jsonl.gz','rt') as f:observations=[json.loads(l) for l in f]
checks['oracle_frames']=len(observations);checks['no_future_schedule']=all(not (set(o)&{'condition','seed','human_delay','blocked_slot','future_actions','success'}) for o in observations)
checks['human_motion_observed']=np.linalg.norm(np.array(observations[0]['bodies']['human_wrist.L']['position'])-observations[min(150,len(observations)-1)]['bodies']['human_wrist.L']['position'])>.05
with h5py.File(out/'trajectory.h5') as h:
 checks['finite_state_and_effort']=all(np.isfinite(h[k][:]).all() for k in ['time','qpos','qvel','actuator_force','mocap_pos','mocap_quat'])
 checks['state_action_alignment']=len(h['time'])==len(json.loads((out/'actions.json').read_text()))==len(observations)
 checks['monotonic_50hz_time']=bool(np.allclose(np.diff(h['time'][:]),.02))
 checks['maximum_actual_joint_speed_rad_s']=float(np.max(np.abs(h['qvel'][:,:73])))
 camera_checks=[]
 for frame in sorted((out/'agent_view').glob('frame_*')):
  calib=json.loads((frame/'calibration.json').read_text())
  for name,c in calib.items():
   dep=np.load(frame/(name+'_depth_m.npy'));seg=np.load(frame/(name+'_segmentation.npy'))
   floor=(seg[:,:,0]==m.geom('floor').id)&(seg[:,:,1]==int(mujoco.mjtObj.mjOBJ_GEOM))
   v,u=np.nonzero(floor);K=np.array(c['K']);T=np.array(c['T_world_from_camera_optical']);z=dep[v,u]
   pts=np.stack([(u-K[0,2])*z/K[0,0],(v-K[1,2])*z/K[1,1],z],-1)@T[:3,:3].T+T[:3,3]
   camera_checks.append(dict(frame=frame.name,camera=name,finite_depth=bool(np.isfinite(dep).all()),floor_points=len(pts),floor_reprojection_max_abs_z_m=float(np.max(np.abs(pts[:,2]))) if len(pts) else None,human_skin_pixels=int(np.sum(seg[:,:,1]==int(mujoco.mjtObj.mjOBJ_SKIN))),valid_labels=bool(np.all(((seg[:,:,1]==-1)&(seg[:,:,0]==-1))|((seg[:,:,1]==int(mujoco.mjtObj.mjOBJ_GEOM))&(seg[:,:,0]>=0)&(seg[:,:,0]<m.ngeom))|((seg[:,:,1]==int(mujoco.mjtObj.mjOBJ_SKIN))&(seg[:,:,0]>=0)&(seg[:,:,0]<m.nskin))|((seg[:,:,1]==int(mujoco.mjtObj.mjOBJ_SITE))&(seg[:,:,0]>=0)&(seg[:,:,0]<m.nsite))))))
checks['cameras']=camera_checks
checks['camera_ground_truth_valid']=all(c['finite_depth'] and c['valid_labels'] and (c['floor_reprojection_max_abs_z_m'] is None or c['floor_reprojection_max_abs_z_m']<.002) for c in camera_checks)
checks['fresh_action_replay']=json.loads((out/'replay.json').read_text()) if (out/'replay.json').exists() else None
checks['physics_grasp_claim']=False
checks['human_review']='pending'
(ROOT/'evaluations/v1_checks.json').write_text(json.dumps(checks,indent=2,default=lambda v:v.item() if isinstance(v,np.generic) else str(v)));print(json.dumps(checks,indent=2,default=lambda v:v.item() if isinstance(v,np.generic) else str(v)))
