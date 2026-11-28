"""Cheap sampled geometry screen before any shared-workspace physics run."""
import argparse,json
from pathlib import Path
import mujoco,numpy as np
from PIL import Image
from hri_benchmark.h103_shared_workspace import build_shared_scene,SharedDiningEnv
from hri_benchmark.workspace_occupancy import ClearanceGate
from hri_benchmark.scene import ROOT


def screen(out,render=False):
 out=Path(out);out.mkdir(parents=True,exist_ok=False)
 build_shared_scene(out/'scene.xml');env=SharedDiningEnv(out/'scene.xml');m,d=env.model,env.data
 groups={}
 for a in env.human.actors:
  groups[a.prefix]={part:[g for g in range(m.ngeom) if m.geom_contype[g] and m.body(int(m.geom_bodyid[g])).name.startswith(a.prefix) and selector(m.body(int(m.geom_bodyid[g])).name.removeprefix(a.prefix))] for part,selector in [('arms',lambda n:n.startswith(('upperarm','lowerarm','wrist','finger'))),('left',lambda n:n.startswith(('upperarm','lowerarm','wrist','finger')) and n.endswith('.L')),('right',lambda n:n.startswith(('upperarm','lowerarm','wrist','finger')) and n.endswith('.R')),('body',lambda n:n.startswith(('spine','neck','head','upperleg','lowerleg')))]}
 fixtures=[g for g in range(m.ngeom) if m.geom_contype[g] and m.geom(g).name.startswith('fixture_')]
 records=[];worst={};coords=[];wrists=[]
 gates={n:ClearanceGate() for n in env.shared_spec['pickup_envelopes']}
 renderer=mujoco.Renderer(m,640,800) if render else None
 option=mujoco.MjvOption();option.geomgroup[3:5]=0;option.sitegroup[:]=0
 frames=[]
 def measure(g,o,kind,t):
  if np.linalg.norm(d.geom_xpos[g]-d.geom_xpos[o])>m.geom_rbound[g]+m.geom_rbound[o]+.002:return
  depth=max(0.,-float(mujoco.mj_geomDistance(m,d,int(g),int(o),.004,None)))
  if depth>worst.get(kind,{}).get('penetration_m',0):worst[kind]=dict(time_s=t,penetration_m=depth,geoms=[m.geom(g).name,m.geom(o).name])
 for tick,t in enumerate(np.linspace(0,14,141)):
  env.human.apply(m,d,float(t));d.time=t;mujoco.mj_forward(m,d)
  coords.append([[a.coordinates(t)[s] for s in ('L','R')] for a in env.human.actors]);wrists.append([[d.xpos[m.body(a.prefix+'wrist.'+s).id].copy() for s in ('L','R')] for a in env.human.actors])
  for group in groups.values():
   for g in group['arms']:
    for o in fixtures:measure(g,o,'fixture',t)
   for g in group['left']+group['right']:
    if 'upperarm' in m.geom(g).name:continue
    for o in group['body']:measure(g,o,'body',t)
   for g in group['left']:
    for o in group['right']:measure(g,o,'other_arm',t)
  for c in d.contact:
   cats={env.geom_categories[c.geom1],env.geom_categories[c.geom2]}
   if 'robot' in cats and ('human' in cats or 'fixture' in cats):
    depth=max(0.,-float(c.dist))
    if depth>worst.get('robot',{}).get('penetration_m',0):worst['robot']=dict(time_s=t,penetration_m=depth,geoms=[m.geom(c.geom1).name,m.geom(c.geom2).name])
   if 'human' in cats and 'object' in cats:
    bodies=[m.body(int(m.geom_bodyid[g])).name for g in (c.geom1,c.geom2)]
    if not any(n.startswith('dish_') for n in bodies):continue
    depth=max(0.,-float(c.dist))
    if depth>worst.get('dish',{}).get('penetration_m',0):worst['dish']=dict(time_s=t,penetration_m=depth,geoms=[m.geom(c.geom1).name,m.geom(c.geom2).name])
  records.append(dict(time_s=float(t),access={n:env.pickup_access(n) for n in gates}))
  if renderer and tick in (0,40,60,100,130):
   panels=[]
   for camera in ('front','diners'):
    renderer.update_scene(d,camera=camera,scene_option=option);panels.append(renderer.render().copy())
   im=Image.fromarray(np.concatenate(panels,axis=1));im.save(out/f'pose_{tick:03}.jpg');frames.append(im)
 q=np.asarray(coords);v=np.diff(q,axis=0)/.1;acc=np.diff(v,axis=0)/.1
 result=dict(scope='sampled geometry only; not physics or grasp validation',worst=worst,peak_joint_speed_rad_s=float(abs(v).max()),peak_joint_acceleration_rad_s2=float(abs(acc).max()),peak_wrist_speed_m_s=float(np.linalg.norm(np.diff(wrists,axis=0)/.1,axis=-1).max()),left_wrist_travel_m=np.linalg.norm(np.diff(np.asarray(wrists)[:,:,0],axis=0),axis=-1).sum(0).tolist())
 result['passed']=all(x['penetration_m']<=.001 for x in worst.values()) and result['peak_joint_speed_rad_s']<=1.5 and result['peak_joint_acceleration_rad_s2']<=12 and result['peak_wrist_speed_m_s']<=.65
 (out/'report.json').write_text(json.dumps(result,indent=2));(out/'occupancy.json').write_text(json.dumps(records,indent=2))
 if renderer:renderer.close()
 print(json.dumps(result,indent=2));return result

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('out');p.add_argument('--render',action='store_true');a=p.parse_args();screen(a.out,a.render)
