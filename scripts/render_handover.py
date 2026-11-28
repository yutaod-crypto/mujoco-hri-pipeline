"""Two synchronized saved-state views of an entire fork-transfer attempt."""
import argparse,json
from pathlib import Path
import numpy as np,mujoco,h5py
from PIL import Image,ImageDraw
from scipy.spatial.transform import Rotation
p=argparse.ArgumentParser(description=__doc__);p.add_argument('episode');a=p.parse_args();out=Path(a.episode)
m=mujoco.MjModel.from_xml_path(str(out/'scene.xml'));d=mujoco.MjData(m)
target=np.array([.365,-.23,1.0]);position=np.array([.75,-.82,1.39]);z=position-target;z/=np.linalg.norm(z);x=np.cross([0,0,1],z);x/=np.linalg.norm(x);y=np.cross(z,x);cid=m.camera('hand_closeup').id;m.cam_pos[cid]=position;m.cam_quat[cid]=Rotation.from_matrix(np.column_stack([x,y,z])).as_quat(scalar_first=True)
(out/'preview_camera.json').write_text(json.dumps(dict(role='external review cameras; robot sensors exported separately',left='front',right=dict(position_world=position.tolist(),target_world=target.tolist())),indent=2))
r=mujoco.Renderer(m,width=480,height=480);opt=mujoco.MjvOption();opt.geomgroup[3:5]=0;opt.sitegroup[:]=0
rows=json.loads((out/'measurements.json').read_text());images=[];index=[];seen=set()
with h5py.File(out/'trajectory.h5') as f:
 terminal_time=float(f['terminal_time'][()])
 for i in sorted(set(range(0,len(f['time']),5))|{len(f['time'])-1}):
  for k in ('qpos','qvel','mocap_pos','mocap_quat'):getattr(d,k)[:]=f[k][i]
  d.time=float(f['time'][i]);mujoco.mj_forward(m,d);parts=[]
  for name in ('front','hand_closeup'):
   r.update_scene(d,camera=name,scene_option=opt);parts.append(r.render().copy())
  im=Image.fromarray(np.concatenate(parts,axis=1));draw=ImageDraw.Draw(im);draw.rectangle((0,0,960,39),fill='#132d35');phase=rows[i]['phase'];draw.text((10,5),f'FORK TRANSFER | {phase.replace("_"," ").upper()} | t={d.time:.2f}s',fill='white');draw.text((10,23),'Scene context',fill='white');draw.text((490,23),'Hand / object detail - same recorded instant',fill='white')
  images.append(im);index.append(dict(frame=len(index),state_index=i,time=d.time,phase=phase))
  if phase not in seen:im.save(out/('phase_'+phase+'.png'));seen.add(phase)
  if len(images)%50==0:print('Rendered',len(images),'paired frames',flush=True)
durations=[round(1000*((index[i+1]['time'] if i+1<len(index) else terminal_time)-row['time'])) for i,row in enumerate(index)]
r.close();images[0].save(out/'preview.gif',save_all=True,append_images=images[1:],duration=durations,loop=0);images[0].save(out/'initial.png');images[-1].save(out/'terminal.png');(out/'preview_frames.json').write_text(json.dumps(index,indent=2));print('Rendered',out,flush=True)
