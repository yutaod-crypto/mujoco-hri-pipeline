"""Render the saved pickup states; no simulation or controller changes."""
import argparse,json
from pathlib import Path
import h5py,mujoco,numpy as np
from PIL import Image,ImageDraw
p=argparse.ArgumentParser();p.add_argument('episode');a=p.parse_args();out=Path(a.episode)
m=mujoco.MjModel.from_xml_path(str(out/'scene.xml'));d=mujoco.MjData(m)
from scipy.spatial.transform import Rotation
cfg=json.loads((out/'execution.json').read_text());origin=np.array(cfg['candidate']['position']);camera_pos=origin+[.22,-.34,.22];target=origin+[.01,0,.09];z=camera_pos-target;z/=np.linalg.norm(z);x=np.cross([0,0,1],z);x/=np.linalg.norm(x);y=np.cross(z,x);cid=m.camera('hand_closeup').id;m.cam_pos[cid]=camera_pos;m.cam_quat[cid]=Rotation.from_matrix(np.column_stack([x,y,z])).as_quat(scalar_first=True)
(out/'preview_camera.json').write_text(json.dumps(dict(role='external diagnostic close-up; not a robot sensor',position_world=camera_pos.tolist(),target_world=target.tolist(),vertical_fov_deg=float(m.cam_fovy[cid])),indent=2))
r=mujoco.Renderer(m,width=640,height=480);opt=mujoco.MjvOption();opt.geomgroup[3:5]=0;opt.sitegroup[:]=0
measurements=json.loads((out/'measurements.json').read_text());images=[];index=[]
with h5py.File(out/'trajectory.h5') as f:
 for i in range(0,len(f['time']),5):
  for k in ['qpos','qvel','mocap_pos','mocap_quat']:getattr(d,k)[:]=f[k][i]
  d.time=float(f['time'][i]);mujoco.mj_forward(m,d);r.update_scene(d,camera='hand_closeup',scene_option=opt)
  im=Image.fromarray(r.render().copy());draw=ImageDraw.Draw(im);draw.rectangle((0,0,640,39),fill='#132d35');draw.text((10,5),f"FORK PICKUP | {measurements[i]['phase'].upper()} | t={d.time:.2f}s",fill='white');draw.text((10,22),'Recorded G1 + W01 action | human takeover not attempted',fill='white');
  if measurements[i]['phase'] in ('approach','close','lift','hold') and not (out/('phase_'+measurements[i]['phase']+'.png')).exists():im.save(out/('phase_'+measurements[i]['phase']+'.png'))
  images.append(im);index.append(dict(frame=len(index),state_index=i,time=d.time))
r.close();images[0].save(out/'preview.gif',save_all=True,append_images=images[1:],duration=100,loop=0);images[0].save(out/'initial.png');images[-1].save(out/'hold.png');(out/'preview_frames.json').write_text(json.dumps(index,indent=2));print('Rendered',out,flush=True)
