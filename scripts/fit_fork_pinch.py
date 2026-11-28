"""Collision-aware W01 fork-neck preshape search, followed by a physical hold probe."""
import xml.etree.ElementTree as E
from pathlib import Path
import time,json,hashlib
import numpy as np,mujoco,h5py
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from hri_benchmark.scene import ROOT,sub,numbers
from hri_benchmark.fork import add_fork,FORK_SPEC
from hri_benchmark.hand_control import W01Controller
out=ROOT/'demonstrations'/('fork_pinch_'+time.strftime('%Y%m%d_%H%M%S'));out.mkdir()
folder=ROOT/'assets/vendor/sharpa/wave_01/right_sharpa_wave';root=E.parse(folder/'right_sharpa_wave.xml').getroot();root.find('compiler').set('meshdir',str(folder/'meshes'))
sub(root,'option',timestep='.001',gravity='9.81 0 0',integrator='implicitfast',iterations='100')
for b in root.find('worldbody/body').iter('body'):b.set('gravcomp','1')
R=np.array([[0,0,-1],[0,1,0],[1,0,0]]);q=Rotation.from_matrix(R).as_quat(scalar_first=True)
add_fork(root,position=(.056,.028,.145),quaternion=q,rests=False)
E.ElementTree(root).write(out/'scene.xml',encoding='unicode');m=mujoco.MjModel.from_xml_path(str(out/'scene.xml'));d=mujoco.MjData(m);h=W01Controller(m,smooth=True)
obj=m.body('fork').id;objgeoms=[g for g in range(m.ngeom) if m.geom_bodyid[g]==obj and m.geom_contype[g]];neck=m.geom('fork_neck').id
hands=[g for g in range(m.ngeom) if m.geom_bodyid[g]!=obj and m.geom_contype[g]];pads=[m.geom('right_thumb_elastomer').id,m.geom('right_index_elastomer').id]
base=h.preset('open');base[:9]=[.95,.18,.65,.25,.72,.66,.02,1.,.60]
def solve(gap,seed):
 def fun(q):
  full=base.copy();full[:9]=q;d.qpos[h.qa]=full;mujoco.mj_forward(m,d);res=[]
  for k,g in enumerate(pads):
   dist=mujoco.mj_geomDistance(m,d,g,neck,1.,None);res.append(350*(dist-gap))
   target=np.array([.046 if k==0 else .066,.028,.150]);res.extend(10*(d.geom_xpos[g]-target))
  for g in hands:
   for o in objgeoms:
    dd=mujoco.mj_geomDistance(m,d,g,o,.02,None);res.append(700*min(0,dd+.0001))
  res.extend(.02*(q-seed[:9]));return res
 sol=least_squares(fun,seed[:9],bounds=(h.low[:9]+1e-6,h.high[:9]-1e-6),max_nfev=200,diff_step=1e-4)
 full=base.copy();full[:9]=sol.x;full=h.clip(full,full);d.qpos[h.qa]=full;mujoco.mj_forward(m,d)
 return full,sol.cost
initial,cost=solve(.0015,base);target,closedcost=solve(-.0001,initial)
d=mujoco.MjData(m);d.qpos[h.qa]=initial;d.ctrl[h.aids]=initial;mujoco.mj_forward(m,d)
penetration=min([c.dist for c in d.contact if obj in m.geom_bodyid[[c.geom1,c.geom2]]]+[0.]);start=d.xpos[obj].copy();records=[]
# Explicit preshape-at-reset diagnostic; this does not count as pickup from a table.
for i in range(2500):
 records.append((d.time,d.qpos.copy(),d.qvel.copy(),d.ctrl.copy()))
 h.update(d,target,.001,contact_guard=True,object_body=obj,force_limit=5.);mujoco.mj_step(m,d)
mujoco.mj_forward(m,d)
with h5py.File(out/'trajectory.h5','w') as f:
 for j,key in enumerate(['time','qpos','qvel','ctrl']):f[key]=np.array([r[j] for r in records])
 f['terminal_qpos']=d.qpos;f['terminal_qvel']=d.qvel
report=dict(track='fork_neck_preshape_probe',fork_spec=FORK_SPEC,exception=None,full_HRI_success=False,physical_handover_success=False,physical_pickup=False,human_review='pending',object_attachment=False,initial_penetration_m=float(penetration),initial=initial.tolist(),target=target.tolist(),cost=cost,closed_cost=closedcost,terminal_displacement_m=float(np.linalg.norm(d.xpos[obj]-start)),finger_forces_n=h.contacts(d,obj)[0])
(out/'report.json').write_text(json.dumps(report,indent=2));(out/'source.py').write_bytes(Path(__file__).read_bytes());(out/'fork.py').write_bytes((ROOT/'src/hri_benchmark/fork.py').read_bytes());print(json.dumps(dict(path=str(out),**report),indent=2))
