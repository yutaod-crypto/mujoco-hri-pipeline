"""Bounded physical component attempt. Keep every attempt and never label a plan success."""
import argparse,gzip,hashlib,json,shutil,time
from pathlib import Path
import h5py,mujoco,numpy as np
from hri_benchmark.scene import ROOT
from hri_benchmark.h103_shared_workspace import SharedDiningEnv,initialize_robot
from hri_benchmark.bimanual_plate import PlateSequence,JointPlateSequence,measure,bilateral_support

class Env(SharedDiningEnv):
 def _audit_substep(self,t):
  super()._audit_substep(t);self.audit_rows[-1]['plate']=measure(self);self.audit_rows[-1]['waist_speed_rad_s']=abs(float(self.data.qvel[self.model.joint('waist_yaw_joint').dofadr[0]]))

def setup(source,audit=True,turn=False):
 spec=json.loads((source/'scene.json').read_text());plan=json.loads((source/'plan.json').read_text());spec['robot_reset_arm_rad']=(json.loads((source/'turn_plan.json').read_text())['reset_arm'] if turn else plan['reset_arm'])
 e=Env(source/'scene.xml',spec,profile='faster',interpolate_ik=True,audit=audit)
 for side,h in e.hand.items():e.data.qpos[h.qa]=plan['open']
 initialize_robot(e,spec)
 e.initial_dishes={e.model.body(i).name:e.data.xpos[i].copy() for i in range(e.model.nbody) if e.model.body(i).name.startswith('dish_')}
 return e,plan

def prefix_screen(source,scope):
 report=json.loads((source/'screen.json').read_text());plan=json.loads((source/'plan.json').read_text());path=json.loads((source/'geometry_path.json').read_text());phases={'reset','left_lower','left_insert','left_close','left_lift'}
 failures=[x for x in report['errors'] if scope=='transfer' or x['phase'] in phases]
 collisions={k:v for k,v in report['collisions'].items() if scope=='transfer' or v['phase'] in phases}
 previous=plan['reset_arm'];delta=0.
 for row in path:
  if scope=='pickup' and row['phase']not in phases:continue
  delta=max(delta,max(float(np.max(abs(np.array(row['arms'][s])-previous[s]))) for s in previous));previous=row['arms']
 e,_=setup(source,False);m,d=e.model,e.data;reset_collisions=[]
 for t in np.linspace(0,6,61):
  e.human.apply(m,d,float(t));mujoco.mj_forward(m,d)
  for c in d.contact:
   cats={e.geom_categories[c.geom1],e.geom_categories[c.geom2]}
   if 'robot' in cats and ('human'in cats or 'fixture'in cats or 'object'in cats) and c.dist<-.0005:
    reset_collisions.append(dict(time_s=float(t),geoms=[m.geom(c.geom1).name,m.geom(c.geom2).name],penetration_m=-float(c.dist)))
 from hri_benchmark.grasp_wrench import required_normal_load
 from scipy.spatial.transform import Rotation
 c=plan['grasp_candidate'];z=Rotation.from_euler('z',45,degrees=True).as_matrix();body=m.body('dish_returned_plate').id
 points=(np.array(c['targets'])-c['origin'])@z.T+d.xpos[body]
 wrench=required_normal_load(points,np.array(c['normals'])@z.T,d.xipos[body],float(m.body_mass[body]))
 wrench['within_local_6n_per_pad_budget']=wrench['feasible'] and wrench['minimum_peak_normal_force_n']<=6.
 result=dict(scope=scope,passed=not failures and not collisions and not reset_collisions and delta<.25 and wrench['within_local_6n_per_pad_budget'],errors=failures,collisions=collisions,wait_pose_collisions=reset_collisions,max_joint_step_rad=delta,static_wrench_proposal=wrench)
 (source/('screen_'+scope+'_with_wrench.json')).write_text(json.dumps(result,indent=2));return result

def run(source,out,scope,effort,turn=False):
 source=Path(source).resolve();out=Path(out).resolve()
 if turn and json.loads((source/'turn_plan.json').read_text()).get('motion_design',{}).get('required'):
  from hri_benchmark.natural_reach import validate_motion_design
  validate_motion_design(source,json.loads((source/'turn_plan.json').read_text()))
 screen=json.loads((source/'turn_admission.json').read_text()) if turn else prefix_screen(source,scope)
 from hri_benchmark.natural_reach import validate_admission_scope
 validate_admission_scope(screen)
 if not screen['passed']:raise ValueError('Geometry screen rejected component: '+json.dumps(screen))
 ledger_path=source/'attempts.json';ledger=json.loads(ledger_path.read_text()) if ledger_path.exists() else dict(physical_trial_budget=2,replay_budget=2,attempts=[])
 if len(ledger['attempts'])>=ledger['physical_trial_budget']:raise ValueError('Physical trial budget exhausted')
 out.mkdir(parents=True,exist_ok=False)
 for n in ('scene.xml','scene.json','plan.json','screen.json','geometry_path.json',('turn_admission.json' if turn else 'screen_'+scope+'_with_wrench.json')):shutil.copy2(source/n,out/n)
 ledger['attempts'].append(dict(path=str(out.relative_to(ROOT)),scope=scope,started_at_ns=time.time_ns(),effort_n=effort));ledger_path.write_text(json.dumps(ledger,indent=2))
 
 if turn and json.loads((source/'turn_plan.json').read_text()).get('motion_design',{}).get('required'):
  for n in ('design_report.json','motion_intents.json'):shutil.copy2(source/n,out/n)
 if turn:
  for n in ('turn_plan.json','turn_screen.json','turn_admission.json'):shutil.copy2(source/n,out/n)
 env,plan=setup(out,turn=turn);m,d=env.model,env.data;controller=JointPlateSequence(json.loads((out/'turn_plan.json').read_text()),effort) if turn else PlateSequence(plan,scope,effort)
 hashes={}
 for p in [*sorted((ROOT/'src/hri_benchmark').glob('*.py')),Path(__file__)]:
  rel=p.relative_to(ROOT);target=out/'source'/rel;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,target);hashes[str(rel)]=hashlib.sha256(p.read_bytes()).hexdigest()
 (out/'source_sha256.json').write_text(json.dumps(hashes,indent=2));(out/'metadata.json').write_text(json.dumps(env.schema,indent=2))
 spec=dict(scope=scope,command_mode='joint_plate_turn' if turn else 'cartesian_plate',full_task_success=False,object_attachments=False,reset_note='Both hands start outside the pickup in declared reachable preshapes. Cup staged on cart at reset, not transferred in this component.',effort_n=effort,human_review='pending')
 (out/'execution.json').write_text(json.dumps(spec,indent=2))
 swept=None;entry_access=None;initial_path_blocked=False
 if env.shared_spec.get('swept_entry_phases'):
  from hri_benchmark.swept_workspace import SweptHumanClearance,combine_access
  swept=SweptHumanClearance.compile(env,[r for r in controller.plan['path'] if r['phase'] in env.shared_spec['swept_entry_phases']])
 rows=[];actions=[];measures=[];maxima=dict(force_n=0.,arm_speed_rad_s=0.,hand_speed_rad_s=0.,protected_displacement_m=0.,waist_speed_rad_s=0.);forbidden=[];error=None;retention=[];carry_violations=0
 print('START',out,flush=True)
 with gzip.open(out/'physics_audit.jsonl.gz','wt') as audit,gzip.open(out/'oracle.jsonl.gz','wt') as oracle:
  try:
   for i in range(3000 if turn else 2000):
    obs=env.observe();mtr=measure(env);access=env.pickup_access('returned_plate')
    if swept is not None:
     access=combine_access(access,swept.observe(d))
     if i==0:initial_path_blocked=access['swept_path_access']['occupied']
    obs['task']['objects']['returned_plate']['screened_path_access']=access
    oracle.write(json.dumps(obs,separators=(',',':'))+'\n')
    before={k:getattr(d,k).copy() for k in ('qpos','qvel','ctrl','mocap_pos','mocap_quat')};t=float(d.time)
    cmd=controller.command(env,mtr,access)
    if d.time!=t or any(not np.array_equal(getattr(d,k),v) for k,v in before.items()):raise ValueError('Controller wrote simulator state')
    if swept is not None and entry_access is None and controller.phase=='left_lower':entry_access=access
    phase=controller.phase;rows.append([t]+[before[k] for k in ('qpos','qvel','ctrl','mocap_pos','mocap_quat')]);actions.append(cmd);mtr.update(phase=phase,pickup_access=access);measures.append(mtr)
    env.step(cmd)
    for row in env.audit_rows:
     row['phase']=phase;audit.write(json.dumps(row,separators=(',',':'))+'\n');p=row['plate']
     maxima['force_n']=max(maxima['force_n'],max(sum(h['finger_force_n'].values()) for h in p['hands'].values()));maxima['arm_speed_rad_s']=max(maxima['arm_speed_rad_s'],row['arm_speed_max']);maxima['hand_speed_rad_s']=max(maxima['hand_speed_rad_s'],row['hand_speed_max']);maxima['protected_displacement_m']=max(maxima['protected_displacement_m'],p['protected_displacement_m'])
     maxima['waist_speed_rad_s']=max(maxima['waist_speed_rad_s'],row['waist_speed_rad_s'])
     if p['forbidden_contacts']:forbidden.append(dict(time_s=row['contact_state_time'],contacts=p['forbidden_contacts']))
     if phase=='done':retention.append(p)
     if phase in ('left_park','turn_to_cart','right_carry') and (not bilateral_support(p,'right') or p['lift_m']<.08 or p['tilt_deg']>=12 or p['support_geoms'] or sum(p['hands']['left']['finger_force_n'].values())>.02):carry_violations+=1
    if i%50==0:print(json.dumps(dict(time=round(d.time,2),phase=phase,lift=mtr['lift_m'],hands=mtr['hands'],forbidden=len(forbidden))),flush=True)
    if controller.failed:break
    if forbidden:controller.failed='forbidden_contact';break
    if maxima['force_n']>25:controller.failed='excessive_hand_contact';break
    if controller.done and len(retention)>=300:break
   else:controller.failed='episode_timeout'
  except Exception as ex:error=repr(ex)
 with h5py.File(out/'trajectory.h5','w') as f:
  for i,k in enumerate(('time','qpos','qvel','ctrl_before_command','mocap_pos','mocap_quat')):f[k]=np.array([r[i] for r in rows])
  for k in ('time','qpos','qvel','ctrl','mocap_pos','mocap_quat'):f['terminal_'+k]=getattr(d,k)
 (out/'actions.json').write_text(json.dumps(actions,separators=(',',':')));(out/'measurements.json').write_text(json.dumps(measures,separators=(',',':')));(out/'events.json').write_text(json.dumps(controller.events,indent=2))
 checks=dict(controller_finished=controller.done and not controller.failed,no_exception=error is None,no_forbidden_contacts=not forbidden,protected_items=maxima['protected_displacement_m']<.005,arm_speed=maxima['arm_speed_rad_s']<1.2,waist_speed=maxima['waist_speed_rad_s']<.8,hand_speed=maxima['hand_speed_rad_s']<2.,retention=len(retention)>=300 and min((r['lift_m'] for r in retention),default=0.)>=.08 and max((r['tilt_deg'] for r in retention),default=180.)<12)
 if scope=='pickup':checks['retention']=checks['retention'] and all(bilateral_support(r,'left') and not r['support_geoms'] for r in retention)
 if scope=='transfer':
  checks['retention']=len(retention)>=300 and carry_violations==0
  checks['cart_support']=bool(retention) and all('fixture_cart_top'in r['support_geoms'] and r['linear_speed_m_s']<.03 and r['tilt_deg']<5 and np.linalg.norm(np.array(r['position'])[:2]-np.array(plan['cart_object'])[:2])<.02 for r in retention)
  checks['both_hands_released']=bool(retention) and all(sum(sum(h['finger_force_n'].values()) for h in r['hands'].values())<.02 for r in retention)
 if swept is not None:
  checks['observed_whole_path_clearance']=bool(initial_path_blocked and entry_access is not None and not entry_access['occupied'])
 report=dict(coordination=dict(swept_gate_enabled=swept is not None,initial_path_blocked=initial_path_blocked,entry_access=entry_access),scope=scope,command_mode='joint_plate_turn' if turn else 'cartesian_plate',component_passed=all(checks.values()),full_task_success=False,checks=checks,duration_s=float(d.time),controller_failure=controller.failed,exception=error,maxima=maxima,forbidden_contacts=forbidden,terminal_measurement=measure(env),human_review='pending',artifact_sha256={n:hashlib.sha256((out/n).read_bytes()).hexdigest() for n in ('scene.xml','trajectory.h5','actions.json','scene.json','plan.json',*(['turn_plan.json'] if turn else []))})
 (out/'report.json').write_text(json.dumps(report,indent=2));print('RESULT',json.dumps({k:v for k,v in report.items() if k not in ('terminal_measurement','artifact_sha256','forbidden_contacts')}),flush=True)
 return report

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('out',type=Path);p.add_argument('--scope',choices=('pickup','transfer'),default='pickup');p.add_argument('--turn',action='store_true');p.add_argument('--effort',nargs=3,type=float,default=[6,4,4]);a=p.parse_args();run(a.source,a.out,a.scope,a.effort,a.turn)
