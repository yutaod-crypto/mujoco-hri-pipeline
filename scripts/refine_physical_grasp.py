"""Bounded physical pickup search. Every candidate and negative control is retained."""
import json,time,hashlib
from pathlib import Path
import numpy as np,mujoco,h5py
from hri_benchmark.scene import ROOT
from hri_benchmark.hand_bench import build
from hri_benchmark.hand_control import W01Controller

base=ROOT/'demonstrations'/('pickup_refine_'+time.strftime('%Y%m%d_%H%M%S'));base.mkdir()
# Same ordinary friction/mass and official mesh model. Vary geometry and joint preset.
candidates=[((.06,.01,.15),.035,(cmc,mcp)) for cmc,mcp in [(1.2,.55),(1.4,.55),(1.6,.55),(1.2,.9),(1.4,.9),(1.6,.9),(1.4,1.2),(1.6,1.2)]]
candidates.append(((.06,.01,.15),.035,'negative'))
allresults=[]
for idx,(center,radius,preset) in enumerate(candidates):
 out=base/f'candidate_{idx:02d}';out.mkdir();initial=build(out/'scene.xml',center,radius,.06,'sphere')
 m=mujoco.MjModel.from_xml_path(str(out/'scene.xml'));d=mujoco.MjData(m);h=W01Controller(m,vmax=1.2,amax=4.,smooth=True);obj=m.body('test_object').id;stage=m.actuator('stage_z_ctrl').id
 mujoco.mj_forward(m,d);penetration=min([c.dist for c in d.contact if obj in m.geom_bodyid[[c.geom1,c.geom2]]]+[0.])
 rows=[];holds=[];fail=None
 try:
  for step in range(700):
   t=d.time;u=np.clip((t-3.5)/1.5,0,1);lift=.16*u**3*(10-15*u+6*u*u)
   target=h.preset('power')
   if preset=='negative':target=h.preset('open')
   else:target[0]=preset[0];target[2]=preset[1]
   if t<.5:target=h.preset('open')
   for j in range(10):
    h.update(d,target,.001,contact_guard=True,object_body=obj,force_limit=6.)
    d.ctrl[stage]=lift;mujoco.mj_step(m,d)
   mujoco.mj_forward(m,d)
   contacts=h.contacts(d,obj)[0];support=any(obj in m.geom_bodyid[[c.geom1,c.geom2]] and m.geom('pedestal').id in (c.geom1,c.geom2) for c in d.contact)
   rows.append((d.time,d.qpos.copy(),d.qvel.copy(),d.ctrl.copy(),d.xpos[obj].copy()))
   if t>=5.5:holds.append(dict(lift=float(d.xpos[obj,2]-initial[2]),contact_fingers=sum(v>.05 for v in contacts.values()),supported=support,speed=float(np.linalg.norm(d.qvel[-6:-3]))))
   if any(w.number for w in d.warning):raise RuntimeError('MuJoCo warning')
 except Exception as e:fail=repr(e)
 result=dict(candidate=idx,center_local=center,radius=radius,preset=preset,initial_penetration_m=float(penetration),exception=fail,minimum_hold_lift_m=min([v['lift'] for v in holds],default=0),two_finger_fraction=float(np.mean([v['contact_fingers']>=2 for v in holds])) if holds else 0,external_support_fraction=float(np.mean([v['supported'] for v in holds])) if holds else 1)
 result['physical_lift_hold']=bool(penetration>=-.001 and not fail and len(holds)>=100 and result['minimum_hold_lift_m']>.12 and result['two_finger_fraction']>.95 and result['external_support_fraction']==0)
 with h5py.File(out/'trajectory.h5','w') as f:
  for j,k in enumerate(['time','qpos','qvel','ctrl','object_position']):f[k]=np.array([row[j] for row in rows])
  f['terminal_qpos']=d.qpos;f['terminal_qvel']=d.qvel
 (out/'report.json').write_text(json.dumps(result,indent=2));allresults.append(result);print(json.dumps(result),flush=True)
report=dict(track='physical_pickup_candidate_search',exception=None,full_HRI_success=False,physical_handover_success=False,human_review='pending',object_attachment=False,candidates=allresults,successful_isolated_candidates=[r['candidate'] for r in allresults if r['physical_lift_hold']])
(base/'report.json').write_text(json.dumps(report,indent=2));(base/'source.py').write_bytes(Path(__file__).read_bytes())
for name in ['hand_bench.py','hand_control.py','scene.py']:(base/name).write_bytes((ROOT/'src/hri_benchmark'/name).read_bytes())
print('ARCHIVE',base,flush=True)
