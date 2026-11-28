"""Audit saved pickup evidence independently of the policy's phase/result labels."""
import argparse,gzip,hashlib,json
from pathlib import Path
import numpy as np,mujoco,h5py
from scipy.spatial.transform import Rotation
p=argparse.ArgumentParser();p.add_argument('episode');a=p.parse_args();out=Path(a.episode)
with h5py.File(out/'trajectory.h5') as trajectory:
 hold_start=float(trajectory['terminal_time'][()])-2.0
m=mujoco.MjModel.from_xml_path(str(out/'scene.xml'));body=m.body('fork').id;rows=[];relative=[];grips=[];supports=[];initial=None
with gzip.open(out/'oracle_observations.jsonl.gz','rt') as f:
 for l in f:
  o=json.loads(l)
  if initial is None:initial=o['bodies']['fork']['position']
  if o['time']<hold_start-1e-7:continue
  obj=o['bodies']['fork'];hand=o['bodies']['right_hand_C_MC'];R=Rotation.from_quat(obj['quaternion_wxyz'],scalar_first=True).as_matrix();origin=np.array(obj['position']);fingers=set();wrong=False;external=False
  for c in o['contacts']:
   ids=[int(m.geom_bodyid[g]) for g in c['geom_ids']]
   if body not in ids or c['wrench_contact_frame'][0]<=0:continue
   other=m.body(ids[1-ids.index(body)]).name
   local=R.T@(np.array(c['position_world'])-origin)
   if other.startswith('right_'):
    wrong|=not (-.007<=local[0]<=.017 and abs(local[1])<=.009 and abs(local[2])<=.0035)
    if c['wrench_contact_frame'][0]>.05:
     for finger in ('thumb','index'):
      if other.startswith('right_'+finger+'_'):fingers.add(finger)
   else:external=True
  rows.append((o['time'],origin[2]-initial[2]));grips.append(fingers=={'thumb','index'} and not wrong);supports.append(external)
  hr=Rotation.from_quat(hand['quaternion_wxyz'],scalar_first=True).inv();relative.append((hr.apply(origin-hand['position']),hr*Rotation.from_quat(obj['quaternion_wxyz'],scalar_first=True)))
with h5py.File(out/'trajectory.h5') as f:
 d=mujoco.MjData(m)
 for k in ['qpos','qvel','mocap_pos','mocap_quat']:getattr(d,k)[:]=f['initial_'+k][()]
 mujoco.mj_forward(m,d)
 initial_pen=min([c.dist for c in d.contact if body in m.geom_bodyid[[c.geom1,c.geom2]]]+[0.])
 contacts_at_reset=[c for c in d.contact if body in m.geom_bodyid[[c.geom1,c.geom2]] and any(m.body(int(m.geom_bodyid[g])).name.startswith(('right_','left_')) for g in [c.geom1,c.geom2])]
 finite=all(np.isfinite(f[k][:]).all() for k in ('time','qpos','qvel','mocap_pos','mocap_quat'))
robot_human=robot_fixture=0
with gzip.open(out/'physics_audit.jsonl.gz','rt') as f:
 for l in f:
  a=json.loads(l);robot_human+=a['human_robot_contact_pairs'];robot_fixture+=a['robot_fixture_contact_pairs_excluding_floor']
replay=json.loads((out/'replay.json').read_text()) if (out/'replay.json').exists() else {}
report=json.loads((out/'report.json').read_text());hold_len=len(rows)
checks=dict(valid_reset=bool(initial_pen>=-1e-6 and not contacts_at_reset),finite_states=finite,unsupported_lift=bool(hold_len>=100 and min(r[1] for r in rows)>.1 and not any(supports)),opposing_neck_contacts=bool(hold_len>=100 and all(grips)),no_robot_human_or_fixture_contact=robot_human==0 and robot_fixture==0,no_adhesion_or_attachments=bool(m.neq==0 and not np.any(m.actuator_trntype==mujoco.mjtTrn.mjTRN_BODY)),fresh_replay=replay.get('passed') is True)
result=dict(schema_version=1,task='fork pickup only',passed=all(checks.values()),checks=checks,hold_samples_50hz=hold_len,minimum_hold_lift_m=min((r[1] for r in rows),default=None),neck_contact_fraction=float(np.mean(grips)) if grips else 0,relative_translation_change_m=float(np.linalg.norm(relative[-1][0]-relative[0][0])) if relative else None,relative_rotation_change_rad=float((relative[-1][1]*relative[0][1].inv()).magnitude()) if relative else None,physical_handover_success=False,human_review='pending',limits='Two-second hold. Fork orientation changes during pickup; handle-first delivery is not validated.',artifact_sha256={name:hashlib.sha256((out/name).read_bytes()).hexdigest() for name in ['scene.xml','trajectory.h5','actions.json','report.json','replay.json','oracle_observations.jsonl.gz','physics_audit.jsonl.gz'] if (out/name).exists()})
(out/'pickup_checks.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2));raise SystemExit(0 if result['passed'] else 1)
