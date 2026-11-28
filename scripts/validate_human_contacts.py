"""Controlled physical sphere impacts on actual mesh-derived human colliders."""
import json,time,hashlib
from pathlib import Path
import xml.etree.ElementTree as E
import numpy as np,mujoco,h5py
from hri_benchmark.scene import ROOT,sub,numbers
from hri_benchmark.human import HumanRig
from hri_benchmark.human_profiles import PROFILES,ACTIONS,specification
from hri_benchmark.contact_metrics import HumanContactMeter

out=ROOT/'demonstrations'/('human_contact_'+time.strftime('%Y%m%d_%H%M%S'));out.mkdir()
manifest=[]
for name in PROFILES:
 for action in ACTIONS:
  human=HumanRig(**specification(name,action));poses=[human.pose(t)[0] for t in (0,2.8,5,8,11)]
  manifest.append(dict(profile=name,action=action,specification=specification(name,action),finite=all(np.isfinite(list(p.values())).all() for p in poses),wrist_samples=[p['wrist.L'].tolist() for p in poses]))
(out/'human_variations.json').write_text(json.dumps(manifest,indent=2))
results=[]
for speed in (.5,1.):
 path=out/f'impact_{speed}';path.mkdir()
 root=E.Element('mujoco',model='human_mesh_impact_probe');sub(root,'option',timestep='.001',gravity='0 0 0',integrator='implicitfast');sub(root,'asset');world=sub(root,'worldbody')
 human=HumanRig(**specification());human.add_to_scene(root)
 ball=sub(world,'body',name='package_probe',pos='.60 .12 1.20');sub(ball,'freejoint',name='probe_free');sub(ball,'geom',name='probe',type='sphere',size='.025',mass='.06',friction='.5 .005 .0001')
 E.ElementTree(root).write(path/'scene.xml',encoding='unicode');m=mujoco.MjModel.from_xml_path(str(path/'scene.xml'));d=mujoco.MjData(m);human.apply(m,d,0);mujoco.mj_forward(m,d)
 initial_penetration=min([c.dist for c in d.contact]+[0]);d.qvel[:3]=[speed,0,0]
 meter=HumanContactMeter(m);rows=[];contact_rows=[]
 for i in range(1000):
  rows.append((d.time,d.qpos.copy(),d.qvel.copy(),d.mocap_pos.copy(),d.mocap_quat.copy()))
  before=d.time;mujoco.mj_step(m,d);contact_rows.append(meter.update(d,.001,before))
 with h5py.File(path/'trajectory.h5','w') as f:
  for j,key in enumerate(['time','qpos','qvel','mocap_pos','mocap_quat']):f[key]=np.array([row[j] for row in rows])
  f['terminal_qpos']=d.qpos;f['terminal_qvel']=d.qvel
 summary=meter.summary();summary.update(speed_m_s=speed,mass_kg=.06,initial_penetration_m=float(initial_penetration),mesh_collider_count=len(human.collision_pieces),nonzero_load_measured=summary['total_normal_impulse_ns']>0)
 (path/'contacts.json').write_text(json.dumps(contact_rows));(path/'summary.json').write_text(json.dumps(summary,indent=2));results.append(summary)
report=dict(track='human_mesh_contact_validation',exception=None,full_HRI_success=False,physical_handover_success=False,human_review='pending',object_attachment=False,variants=len(PROFILES),action_families=len(ACTIONS),conditions=len(manifest),source='https://github.com/makehumancommunity/makehuman',variant_scope='Synthetic stature/width/clothing variations of one source mesh, not independent scanned identities',impacts=results)
(out/'report.json').write_text(json.dumps(report,indent=2));(out/'source.py').write_bytes(Path(__file__).read_bytes())
for name in ['human.py','human_profiles.py','contact_metrics.py']:(out/name).write_bytes((ROOT/'src/hri_benchmark'/name).read_bytes())
print(json.dumps(dict(path=str(out),**report),indent=2))
assert all(x['nonzero_load_measured'] and x['initial_penetration_m']>=-.0001 for x in results)
assert all(x['finite'] for x in manifest)
