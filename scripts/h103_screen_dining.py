"""Offline sampled mesh clearance screen; never modifies a running episode."""
import json,mujoco,numpy as np
from scipy.spatial.transform import Rotation
from hri_benchmark.dining_scene import build_scene
from hri_benchmark.scene import ROOT

def screen(out=None):
 out=out or ROOT/'evaluations/h103_geometry_screen';out.mkdir(parents=True,exist_ok=True);h=build_scene(out/'scene.xml');m=mujoco.MjModel.from_xml_path(str(out/'scene.xml'));d=mujoco.MjData(m)
 moving=np.array([g for g in range(m.ngeom) if (m.geom(g).name.startswith('utensil_') or m.geom(g).name.startswith('human_') and any(p in m.geom(g).name for p in ('lowerarm','wrist','finger','head'))) and m.geom_contype[g]])
 fixtures=np.array([g for g in range(m.ngeom) if m.geom(g).name.startswith('fixture_') and m.geom_contype[g]])
 maximum=0.;worst=None
 for t in np.linspace(0,14,701):
  for a in h.actors:
   p,r=a.pose(t)
   for n in a.names:
    b=m.body(a.prefix+n).id;q=Rotation.from_matrix(r[n]).as_quat(scalar_first=True)
    if m.body_mocapid[b]>=0:
     j=m.body_mocapid[b];d.mocap_pos[j]=p[n];d.mocap_quat[j]=q
    else:
     qa=m.jnt_qposadr[m.body_jntadr[b]];d.qpos[qa:qa+3]=p[n];d.qpos[qa+3:qa+7]=q
  mujoco.mj_kinematics(m,d)
  distance=np.linalg.norm(d.geom_xpos[moving,None]-d.geom_xpos[fixtures][None],axis=-1)
  near=distance<m.geom_rbound[moving,None]+m.geom_rbound[fixtures][None]+.002
  for i,j in np.argwhere(near):
   g,o=int(moving[i]),int(fixtures[j]);depth=max(0.,-mujoco.mj_geomDistance(m,d,g,o,.004,None))
   if depth>maximum:maximum=depth;worst=dict(time=float(t),geoms=[m.geom(g).name,m.geom(o).name])
 result=dict(passed=maximum<=.001,maximum_penetration_m=float(maximum),worst_pair=worst,samples=701,scope='Both forearms, wrists, fingers, heads and attached incidental utensils versus fixed scene furniture; geometry screen only, not physical retention')
 (out/'report.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2));return result
if __name__=='__main__':
 raise SystemExit(0 if screen()['passed'] else 1)
