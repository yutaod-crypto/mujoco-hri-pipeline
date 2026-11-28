"""Independently recompute entry clearance and physical transfer evidence.

Uses saved actual robot/human states for geometry, and every recorded physics
substep for grasp/support evidence. It never advances physics or moves objects
in a running episode. This is separate from the controller's transition flags.
"""
import argparse,gzip,hashlib,importlib.util,json,sys
from pathlib import Path
import h5py,mujoco,numpy as np
ROOT=Path(__file__).resolve().parents[1]


def verify(out):
 out=Path(out).resolve();report=json.loads((out/'report.json').read_text())
 for name,digest in report['artifact_sha256'].items():
  if hashlib.sha256((out/name).read_bytes()).hexdigest()!=digest:raise ValueError('Changed recorded artifact: '+name)
 for name,digest in json.loads((out/'source_sha256.json').read_text()).items():
  if hashlib.sha256((out/'source'/name).read_bytes()).hexdigest()!=digest:raise ValueError('Changed archived runtime: '+name)
 sys.path.insert(0,str(out/'source/src'))
 import hri_benchmark.scene as scene
 scene.ROOT=ROOT
 from hri_benchmark.swept_workspace import SweptHumanClearance,combine_access
 from hri_benchmark.workspace_occupancy import ClearanceGate
 spec=importlib.util.spec_from_file_location('archived_plate_trial',out/'source/scripts/h103_bimanual_trial.py');trial=importlib.util.module_from_spec(spec);spec.loader.exec_module(trial)
 env,_=trial.setup(out,False,True);m,d=env.model,env.data;plan=json.loads((out/'turn_plan.json').read_text());measured=json.loads((out/'measurements.json').read_text());actions=json.loads((out/'actions.json').read_text())
 path=[r for r in plan['path']if r['phase']in env.shared_spec['swept_entry_phases']];swept=SweptHumanClearance.compile(env,path);gate=ClearanceGate();rows=[];mismatches=0;entry=None;first_allowed=None;first_clear=None;initial_blocked=None;initial_blockers=[];unauthorized=[];wait_command_error=0.;wait_finger_force=0.
 entry_phase=plan['phases'][0]['name'];approach_phases={'wait_clear',entry_phase,'left_lower','left_insert','left_close'}
 with h5py.File(out/'trajectory.h5')as f:
  times=f['time'][:];terminal=float(f['terminal_time'][()])
  if len(times)!=len(measured)or len(actions)!=len(times):raise ValueError('Missing observations or commands')
  for i,t in enumerate(times):
   phase=measured[i]['phase']
   # Entry/approach admission is the implemented scope. Later phases are
   # protected by recorded contact checks, not an invented recovery policy.
   if phase not in approach_phases:break
   for k in ('qpos','qvel','mocap_pos','mocap_quat'):getattr(d,k)[:]=f[k][i]
   d.time=float(t);mujoco.mj_kinematics(m,d)
   access=combine_access(env.pickup_access('returned_plate'),swept.observe(d));status=gate.update(access,float(t));saved=measured[i]['pickup_access']
   if initial_blocked is None:
    initial_blocked=access['swept_path_access']['occupied'];initial_blockers=access['swept_path_access']['blockers']
   if first_clear is None and not access['occupied']:first_clear=float(t)
   if first_allowed is None and status['allowed']:first_allowed=float(t)
   if phase==entry_phase and entry is None:entry=float(t)
   if phase!='wait_clear'and not status['allowed']:unauthorized.append(dict(time_s=float(t),phase=phase))
   if access['occupied']!=saved['occupied']or access['swept_path_access']['occupied']!=saved['swept_path_access']['occupied']or access['swept_path_access']['path_sha256']!=saved['swept_path_access']['path_sha256']:mismatches+=1
   if phase=='wait_clear':
    wait_command_error=max(wait_command_error,abs(actions[i]['waist_yaw_rad']),*(float(np.max(abs(np.array(actions[i][s]['joint_positions_rad'])-plan['reset_arm'][s])))for s in ('left','right')))
    wait_finger_force=max(wait_finger_force,sum(sum(h['finger_force_n'].values())for h in measured[i]['hands'].values()))
   rows.append(dict(time_s=float(t),phase=phase,occupied=access['occupied'],gate=status,blocking_bodies=sorted(set(b['body']for b in access['blockers']))))
   if i%500==0:print('Coordination audit',round(float(t),2),flush=True)
 oracle_rows=0;oracle_mismatches=0
 with gzip.open(out/'oracle.jsonl.gz','rt')as stream:
  for line in stream:
   obs=json.loads(line);i=oracle_rows;oracle_rows+=1
   if i>=len(measured):oracle_mismatches+=1;continue
   observed=obs.get('task',{}).get('objects',{}).get('returned_plate',{}).get('screened_path_access',{})
   expected=measured[i]['pickup_access']
   if (abs(obs.get('time',-1)-times[i])>1e-8 or observed.get('occupied')!=expected['occupied']
       or observed.get('swept_path_access',{}).get('path_sha256')!=swept.path_sha256
       or observed.get('swept_path_access',{}).get('future_human_motion_included')is not False):oracle_mismatches+=1
 def opposed(p,s):
  f=p['hands'][s]['finger_force_n'];return f['thumb']>=.1 and sum(f[n]for n in ('index','middle','ring','pinky'))>=.2
 count=0;clock_error=0.;forbidden=0;best={k:0. for k in ('left_retention','shared_load','right_only','stable_cart')};streak={k:0 for k in best};ordered_windows={};goal=np.array(json.loads((out/'plan.json').read_text())['cart_object']);carry_violations=0;final_cart=True
 with gzip.open(out/'physics_audit.jsonl.gz','rt')as f:
  for line in f:
   row=json.loads(line);p=row['plate'];t=row['contact_state_time'];clock_error=max(clock_error,abs(t-count*.001),abs(row['time']-(count+1)*.001));count+=1
   retained=p['lift_m']>=.08 and p['tilt_deg']<12 and not p['support_geoms'];left=opposed(p,'left');right=opposed(p,'right');donor_released=sum(p['hands']['left']['finger_force_n'].values())<.02
   placed='fixture_cart_top'in p['support_geoms']and p['linear_speed_m_s']<.03 and p['tilt_deg']<5 and np.linalg.norm(np.array(p['position'])[:2]-goal[:2])<.02 and sum(sum(h['finger_force_n'].values())for h in p['hands'].values())<.02
   conditions=dict(left_retention=retained and left and row['phase']in ('left_lift','left_carry'),shared_load=retained and left and right and p['hands']['right']['upward_force_n']>=.4*.1*9.81 and row['phase']in ('right_close','left_release'),right_only=retained and right and donor_released and row['phase']in ('left_clear','left_park','turn_to_cart','right_carry'),stable_cart=placed and row['phase']=='done')
   for key,okay in conditions.items():
    streak[key]=streak[key]+1 if okay else 0;duration=streak[key]*.001;best[key]=max(best[key],duration)
    threshold=.3 if key=='stable_cart'else .15
    if duration>=threshold-1e-9 and key not in ordered_windows:ordered_windows[key]=dict(start_s=t-duration+.001,end_s=t+.001)
   forbidden+=len(p['forbidden_contacts'])
   if row['phase']in ('left_park','turn_to_cart','right_carry')and not(retained and right and donor_released):carry_violations+=1
   if row['time']>terminal-.3+1e-8:final_cart &= placed
 keys=('left_retention','shared_load','right_only','stable_cart');order_ok=all(k in ordered_windows for k in keys)and all(ordered_windows[a]['end_s']<=ordered_windows[b]['start_s']+1e-8 for a,b in zip(keys,keys[1:]))
 body=m.body('dish_returned_plate').id;j=int(m.body_jntadr[body]);no_attachment=int(m.jnt_type[j])==int(mujoco.mjtJoint.mjJNT_FREE)and m.body_mocapid[body]<0 and not any(int(x)==body for x in m.eq_obj1id)and not any(int(x)==body for x in m.eq_obj2id)and not any(int(x)==j for x in m.actuator_trnid[:,0])
 checks=dict(current_path_available_to_agent=oracle_rows==len(times)and oracle_mismatches==0,complete_state_clock=bool(np.allclose(times,np.arange(len(times))*.02,atol=1e-8,rtol=0)and abs(terminal-len(times)*.02)<1e-8),complete_physics_clock=count==round(terminal*1000)and clock_error<1e-8,initial_path_actually_blocked=bool(initial_blocked),clearance_recomputed_matches_recording=mismatches==0,entry_after_continuous_observed_clearance=entry is not None and first_allowed is not None and abs(entry-first_allowed)<1e-8 and not unauthorized,commands_hold_during_wait=wait_command_error<1e-10,no_grasp_during_wait=wait_finger_force<.02,ordered_sustained_transfer_evidence=bool(order_ok),continuous_receiver_only_carry=carry_violations==0,final_cart_support_and_release=bool(final_cart and best['stable_cart']>=.3-1e-9),no_forbidden_contacts=forbidden==0,free_unactuated_unattached_task_object=bool(no_attachment))
 result=dict(passed=all(checks.values()),checks=checks,scope='one obstructed plate component; not full H1-03',full_task_success=False,first_clear_observation_s=first_clear,first_permitted_entry_s=first_allowed,actual_entry_s=entry,entry_phase=entry_phase,initial_blockers=initial_blockers,maximum_wait_command_error_rad=wait_command_error,maximum_wait_finger_force_n=wait_finger_force,maximum_continuous_evidence_s=best,first_sustained_evidence_windows=ordered_windows,physics_rows=count,maximum_clock_error_s=clock_error,artifact_sha256={n:hashlib.sha256((out/n).read_bytes()).hexdigest()for n in ('scene.xml','scene.json','trajectory.h5','measurements.json','actions.json','physics_audit.jsonl.gz','oracle.jsonl.gz','turn_plan.json')})
 (out/'coordination_audit.json').write_text(json.dumps(result,indent=2));(out/'entry_observations.json').write_text(json.dumps(rows,separators=(',',':')));print(json.dumps({k:v for k,v in result.items()if k not in ('initial_blockers','artifact_sha256')},indent=2),flush=True);return result

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('episode');a=p.parse_args();raise SystemExit(0 if verify(a.episode)['passed']else 1)
