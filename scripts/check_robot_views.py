"""Verify mounted camera synchrony, moving extrinsics and object visibility."""
import argparse,json
from pathlib import Path
import numpy as np,mujoco
from PIL import Image
p=argparse.ArgumentParser();p.add_argument('episode');a=p.parse_args();out=Path(a.episode)
m=mujoco.MjModel.from_xml_path(str(out/'scene.xml'));index=json.loads((out/'camera_frames.json').read_text());names=('robot_head','left_wrist','right_wrist');samples=[];positions={n:[] for n in names}
object_names=['fork'] if mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,'fork')>=0 else ['package_0','package_1']
objgeoms={n:[g for g in range(m.ngeom) if m.geom_bodyid[g]==m.body(n).id] for n in object_names}
for row in index['frames']:
 folder=out/row['path'];cal=json.loads((folder/'calibration.json').read_text());entry={'time':row['time'],'objects':{}}
 assert set(cal)==set(names)
 for name in names:
  c=cal[name];assert abs(c['time']-row['time'])<1e-10
  T=np.array(c['T_world_from_camera_optical']);assert np.allclose(T[:3,:3].T@T[:3,:3],np.eye(3),atol=1e-8)
  positions[name].append(T[:3,3]);seg=np.load(folder/(name+'_segmentation.npy'));rgb=np.array(Image.open(folder/(name+'_rgb.png')));depth=np.load(folder/(name+'_depth_m.npy'))
  assert np.isfinite(depth).all() and np.min(depth)>0
  entry['objects'][name]={}
  for obj,ids in objgeoms.items():
   mask=np.isin(seg[:,:,0],ids)&(seg[:,:,1]==int(mujoco.mjtObj.mjOBJ_GEOM));count=int(mask.sum())
   entry['objects'][name][obj]=dict(visible_pixels=count,median_rgb=np.median(rgb[mask],axis=0).tolist() if count else None)
 samples.append(entry)
result=dict(robot_cameras=list(names),frames_per_camera=len(samples),camera_hz=index['camera_hz'],synchronized=True,calibration_valid=True,
 body_mounts={n:m.body(int(m.cam_bodyid[m.camera(n).id])).name for n in names},
 camera_world_translation_range_m={n:np.ptp(np.array(v),axis=0).tolist() for n,v in positions.items()},
 each_object_visible_in_robot_views=all(any(s['objects'][c][o]['visible_pixels']>=25 for c in names for s in samples) for o in objgeoms),
 head_sees_all_objects_at_reset=all(samples[0]['objects']['robot_head'][o]['visible_pixels']>=25 for o in objgeoms),samples=samples)
(out/'camera_checks.json').write_text(json.dumps(result,indent=2));print(json.dumps({k:v for k,v in result.items() if k!='samples'},indent=2))
assert result['each_object_visible_in_robot_views'] and result['head_sees_all_objects_at_reset']
assert np.linalg.norm(result['camera_world_translation_range_m']['right_wrist'])>.01
