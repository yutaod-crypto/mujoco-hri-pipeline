"""Export the three mounted sensors at saved-state timestamps, without resimulation."""
import argparse,json,hashlib
from pathlib import Path
import h5py,mujoco
from hri_benchmark.observations import cameras
p=argparse.ArgumentParser(description=__doc__);p.add_argument('episode');a=p.parse_args();out=Path(a.episode)
m=mujoco.MjModel.from_xml_path(str(out/'scene.xml'));d=mujoco.MjData(m);m.vis.quality.offsamples=0
renderer=mujoco.Renderer(m,width=640,height=480);rows=[];names=('robot_head','left_wrist','right_wrist')
try:
 with h5py.File(out/'trajectory.h5') as f:
  for i in range(0,len(f['time']),10):
   for k in ('qpos','qvel','mocap_pos','mocap_quat'):getattr(d,k)[:]=f[k][i]
   d.time=float(f['time'][i]);mujoco.mj_forward(m,d);rel=f'agent_view/frame_{i:04d}'
   cameras(m,d,out/rel,width=640,height=480,names=names,pointcloud=i==0,renderer=renderer)
   rows.append(dict(state_index=i,time=d.time,path=rel,camera_names=list(names)))
   if len(rows)%25==0:print('Exported',len(rows),'synchronized camera frames',flush=True)
finally:renderer.close()
result=dict(camera_hz=5,source='saved pre-action simulation states; no resimulation',frames=rows,
 trajectory_sha256=hashlib.sha256((out/'trajectory.h5').read_bytes()).hexdigest(),scene_sha256=hashlib.sha256((out/'scene.xml').read_bytes()).hexdigest())
(out/'camera_frames.json').write_text(json.dumps(result,indent=2));print('Saved',len(rows),'frames per mounted camera',flush=True)
