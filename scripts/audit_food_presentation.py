"""Independent binding/clock check for the visual-only archived-food correction."""
import hashlib,json
from pathlib import Path
import h5py,mujoco,numpy as np


def verify(episode):
 p=Path(episode);meta=json.loads((p/'presentation.json').read_text());render=json.loads((p/'render_metadata.json').read_text());m=mujoco.MjModel.from_xml_path(str(p/'scene.xml'));d=mujoco.MjData(m);bindings=meta['bindings'];checks={}
 checks['matching_render_bindings']=meta['bindings']==render['presentation']['bindings']
 checks['decoration_only']=all(not m.geom_contype[b['geom_id']] and not m.geom_conaffinity[b['geom_id']] and m.geom_bodyid[b['geom_id']]==0 for b in bindings)
 checks['correct_body_ids']=all(m.body(b['plate_body']).id==b['plate_body_id'] and m.geom(b['geom_name']).id==b['geom_id'] for b in bindings)
 checks['exactly_two_complete_clusters']=len(bindings)==10 and sorted({b['plate_body'] for b in bindings})==['dish_active_plate','dish_active_plate_guest2']
 groups={name:[b for b in bindings if b['plate_body']==name] for name in {b['plate_body'] for b in bindings}}
 local_ok=True
 for name,items in groups.items():
  v=np.array([b['position_plate_m'] for b in items]);local_ok &= len(items)==5 and np.allclose(v[:,:2].mean(0),0,atol=1e-12) and np.max(np.linalg.norm(v[:,:2],axis=1))+.012<.053 and np.allclose(v[:,2]-.005,.0032,atol=1e-12)
 checks['centered_inside_plate_well_and_on_surface']=bool(local_ok)
 maxima=0.
 with h5py.File(p/'trajectory.h5') as f, h5py.File(p/'food_visual_ground_truth.h5','w') as out:
  t=f['time'][:];out['time']=t;out['geom_id']=[b['geom_id'] for b in bindings];out['plate_body_id']=[b['plate_body_id'] for b in bindings]
  pos=out.create_dataset('position_world_m',(len(t),len(bindings),3),dtype='f8');rot=out.create_dataset('rotation_world',(len(t),len(bindings),3,3),dtype='f8');out.attrs['scope']='Visual-only food transforms; physics trajectory and raw oracle unchanged'
  for i in range(len(t)):
   d.qpos[:]=f['qpos'][i];mujoco.mj_kinematics(m,d)
   for j,b in enumerate(bindings):
    body=b['plate_body_id'];rotation=d.xmat[body].reshape(3,3);pos[i,j]=d.xpos[body]+rotation@b['position_plate_m'];rot[i,j]=rotation
   for name,items in groups.items():
    ids=[bindings.index(b) for b in items];body=items[0]['plate_body_id'];expected=d.xpos[body]+d.xmat[body].reshape(3,3)@[0,0,.0082];maxima=max(maxima,float(np.linalg.norm(pos[i,ids].mean(0)-expected)))
  checks['all_recorded_frames_centered']=maxima<1e-12
 with h5py.File(p/'robot_cameras.h5') as camera:checks['camera_times_align']=bool(np.array_equal(camera['time'][:],t[camera['state_index'][:]]))
 evidence=dict(passed=all(checks.values()),checks=checks,scope='Independent visual-binding geometry and clock audit; no food dynamics or visual acceptance claim',state_samples=len(t),maximum_centroid_error_m=maxima,artifact_sha256={n:hashlib.sha256((p/n).read_bytes()).hexdigest() for n in ('scene.xml','trajectory.h5','presentation.json','render_metadata.json','food_visual_ground_truth.h5')})
 (p/'food_presentation_audit.json').write_text(json.dumps(evidence,indent=2));print(json.dumps(evidence,indent=2));return evidence
if __name__=='__main__':
 import argparse
 parser=argparse.ArgumentParser();parser.add_argument('episode');a=parser.parse_args();raise SystemExit(0 if verify(a.episode)['passed'] else 1)
