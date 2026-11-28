"""Cache an exact archived prefix once, then test repairs from that checkpoint."""
import argparse,gzip,hashlib,json,shutil,sys,time
from pathlib import Path
import h5py,mujoco,numpy as np
from hri_benchmark.checkpoints import save_checkpoint,restore_checkpoint,digest
from hri_benchmark.bimanual_plate import JointPlateSequence,measure
from hri_benchmark.swept_workspace import SweptHumanClearance,combine_access
ROOT=Path(__file__).resolve().parents[1]


def setup_function(study):
 import importlib.util
 spec=importlib.util.spec_from_file_location('repair_trial',study/'scripts/h103_bimanual_trial.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
 return module.setup


def check_runtime(episode,study):
 changed=[]
 for rel,expected in json.loads((episode/'source_sha256.json').read_text()).items():
  if not rel.startswith('src/hri_benchmark/'):continue
  current=study/'runtime/hri_benchmark'/Path(rel).name
  if hashlib.sha256(current.read_bytes()).hexdigest()!=expected:changed.append(Path(rel).name)
 if set(changed)-{'swept_workspace.py'}:raise ValueError('Unapproved replay-runtime changes: '+repr(changed))
 return changed


def build(episode,study,out,target):
 changed=check_runtime(episode,study);env,_=setup_function(study)(episode,False,True);plan=json.loads((episode/'turn_plan.json').read_text());policy=JointPlateSequence(plan)
 actions=json.loads((episode/'actions.json').read_text());measurements=json.loads((episode/'measurements.json').read_text());maximum=0.;started=time.monotonic()
 with h5py.File(episode/'trajectory.h5')as f:
  times=f['time'][:];stop=int(np.argmin(abs(times-target)))
  if stop<=0 or stop>=len(times)or abs(times[stop]-target)>1e-7:raise ValueError('Checkpoint time must match an archived pre-action state before failure')
  for i in range(stop+1):
   for name in ('qpos','qvel','ctrl','mocap_pos','mocap_quat'):
    maximum=max(maximum,float(np.max(abs(getattr(env.data,name)-f['ctrl_before_command'if name=='ctrl'else name][i]),initial=0)))
   maximum=max(maximum,abs(float(env.data.time)-float(times[i])))
   if maximum>1e-9:raise ValueError('Archived prefix replay mismatch: '+str(maximum))
   if i==stop:break
   command=policy.command(env,measurements[i],measurements[i]['pickup_access'])
   if digest(command)!=digest(actions[i]):raise ValueError('Controller prefix differs at command '+str(i))
   env.audit_enabled=(i==stop-1);env.step(actions[i])
   if i%250==0:print('CACHE_PREFIX',round(env.data.time,2),'maximum_state_error',maximum,flush=True)
 provenance=dict(source_episode=str(episode.relative_to(ROOT)),source_artifact_sha256=json.loads((episode/'report.json').read_text())['artifact_sha256'],commands_replayed=stop,maximum_prefix_state_error=maximum,controller_commands_match=True,runtime_changes=changed,changed_swept_monitor_not_used_in_prefix_reconstruction=True,prefix_contact_history_not_reaccumulated=True,measurement_scope='Local continuation; original complete prefix contact audit remains in source episode',wall_seconds=time.monotonic()-started)
 save_checkpoint(out,env,policy,provenance);print('CACHED',out,'at',env.data.time,'phase',policy.phase,flush=True)


def resume(study,checkpoint,out,stop_phase,max_seconds,allow_suffix_edit=False):
 ledger_path=study/'local_attempts.json';ledger=json.loads(ledger_path.read_text());
 if json.loads((study/'turn_plan.json').read_text()).get('motion_design',{}).get('required'):
  from hri_benchmark.natural_reach import validate_motion_design
  validate_motion_design(study,json.loads((study/'turn_plan.json').read_text()))
 if allow_suffix_edit:
  admission=json.loads((study/'turn_admission.json').read_text())
  if not admission['passed']:raise ValueError('Changed suffix requires passing geometry admission')
  from hri_benchmark.natural_reach import validate_admission_scope
  validate_admission_scope(admission,stop_phase)
  for name,expected in admission['artifact_sha256'].items():
   if hashlib.sha256((study/name).read_bytes()).hexdigest()!=expected:raise ValueError('Stale suffix admission: '+name)
  for name,expected in admission.get('runtime_sha256',{}).items():
   if hashlib.sha256((study/'runtime/hri_benchmark'/name).read_bytes()).hexdigest()!=expected:raise ValueError('Stale runtime admission: '+name)
 if len(ledger['attempts'])>=ledger['budget']:raise ValueError('Local diagnostic budget exhausted')
 out.mkdir(parents=True,exist_ok=False);setup=setup_function(study);env,_=setup(study,True,True);plan=json.loads((study/'turn_plan.json').read_text());policy=JointPlateSequence(plan);restored=restore_checkpoint(checkpoint,env,policy,allow_suffix_edit=allow_suffix_edit);start=float(env.data.time)
 ledger['attempts'].append(dict(path=str(out.relative_to(ROOT)),checkpoint=str(checkpoint.relative_to(ROOT)),start_time_s=start,stop_phase=stop_phase,max_seconds=max_seconds));ledger_path.write_text(json.dumps(ledger,indent=2))
 for name in ('scene.xml','scene.json','turn_plan.json','plan.json'):shutil.copy2(study/name,out/name)
 if plan.get('motion_design',{}).get('required'):
  for name in ('design_report.json','motion_intents.json'):shutil.copy2(study/name,out/name)
 shutil.copytree(study/'runtime',out/'source/runtime');shutil.copy2(Path(__file__),out/'source/h103_checkpoint_repair.py');shutil.copy2(study/'scripts/h103_bimanual_trial.py',out/'source/h103_bimanual_trial.py')
 (out/'source_sha256.json').write_text(json.dumps({str(p.relative_to(out/'source')):hashlib.sha256(p.read_bytes()).hexdigest()for p in sorted((out/'source').rglob('*.py'))},indent=2))
 (out/'execution.json').write_text(json.dumps(dict(scope='checkpoint local diagnostic',from_reset=False,full_task_success=False,start_time_s=start,checkpoint=str(checkpoint.relative_to(ROOT)),checkpoint_manifest=json.loads((checkpoint/'manifest.json').read_text()),initial_source=restored['provenance'],stop_phase=stop_phase),indent=2))
 guard=SweptHumanClearance.compile(env,[r for r in plan['path']if r['phase']in env.shared_spec['swept_entry_phases']]);records=[];actions=[];measurements=[];forbidden=[];maximum=dict(force_n=0.,arm_speed_rad_s=0.,hand_speed_rad_s=0.,protected_displacement_m=0.);error=None;passed=False;last_phase=policy.phase;checkpoint_phase=None
 with gzip.open(out/'physics_audit.jsonl.gz','wt')as audit:
  try:
   while float(env.data.time)-start<max_seconds:
    d=env.data
    if policy.phase!=checkpoint_phase:
     save_checkpoint(out/'checkpoints'/f'{len(records):05d}_{policy.phase}',env,policy,dict(source_local_diagnostic=str(out.relative_to(ROOT)),trigger='phase_entry',from_reset=False))
     checkpoint_phase=policy.phase
    obs=env.observe();mtr=measure(env);access=combine_access(env.pickup_access('returned_plate'),guard.observe(d));before={k:getattr(d,k).copy()for k in ('qpos','qvel','ctrl','mocap_pos','mocap_quat')};t=float(d.time);cmd=policy.command(env,mtr,access)
    if d.time!=t or any(not np.array_equal(getattr(d,k),v)for k,v in before.items()):raise ValueError('Controller wrote simulator state')
    records.append([t]+[before[k]for k in ('qpos','qvel','ctrl','mocap_pos','mocap_quat')]);actions.append(cmd);mtr.update(phase=policy.phase,pickup_access=access);measurements.append(mtr)
    env.step(cmd)
    for row in env.audit_rows:
     row['phase']=policy.phase;audit.write(json.dumps(row,separators=(',',':'))+'\n');plate=row['plate'];forbidden.extend(plate['forbidden_contacts']);maximum['force_n']=max(maximum['force_n'],max(sum(h['finger_force_n'].values())for h in plate['hands'].values()));maximum['arm_speed_rad_s']=max(maximum['arm_speed_rad_s'],row['arm_speed_max']);maximum['hand_speed_rad_s']=max(maximum['hand_speed_rad_s'],row['hand_speed_max']);maximum['protected_displacement_m']=max(maximum['protected_displacement_m'],plate['protected_displacement_m'])
    if len(records)%50==1 or policy.phase!=last_phase:print('LOCAL',round(d.time,2),policy.phase,'lift',round(mtr['lift_m'],4),'force',round(maximum['force_n'],3),'forbidden',len(forbidden),flush=True);last_phase=policy.phase
    if policy.failed or forbidden or maximum['force_n']>25:break
    if policy.phase==stop_phase or policy.done:passed=True;break
   else:error='local_time_budget_exhausted'
  except Exception as exc:error=repr(exc)
 with h5py.File(out/'trajectory.h5','w')as f:
  for i,k in enumerate(('time','qpos','qvel','ctrl_before_command','mocap_pos','mocap_quat')):f[k]=np.array([r[i]for r in records])
  for k in ('time','qpos','qvel','ctrl','mocap_pos','mocap_quat'):f['terminal_'+k]=getattr(env.data,k)
 (out/'actions.json').write_text(json.dumps(actions,separators=(',',':')));(out/'measurements.json').write_text(json.dumps(measurements,separators=(',',':')));(out/'events.json').write_text(json.dumps(policy.events,indent=2))
 passed=bool(passed and error is None and not policy.failed and not forbidden and maximum['force_n']<=25 and maximum['arm_speed_rad_s']<1.2 and maximum['hand_speed_rad_s']<2 and maximum['protected_displacement_m']<.005)
 report=dict(local_segment_passed=passed,component_passed=False,full_task_success=False,scope='checkpoint diagnostic only; endpoint is an observed controller transition, not full workflow evidence',start_time_s=start,end_time_s=float(env.data.time),duration_s=float(env.data.time)-start,stop_phase=stop_phase,terminal_phase=policy.phase,controller_failure=policy.failed,exception=error,maxima=maximum,forbidden_contacts=forbidden,human_review='pending',artifact_sha256={n:hashlib.sha256((out/n).read_bytes()).hexdigest()for n in ('scene.xml','trajectory.h5','actions.json','measurements.json','turn_plan.json')});(out/'report.json').write_text(json.dumps(report,indent=2))
 save_checkpoint(out/'end_checkpoint',env,policy,dict(source_local_diagnostic=str(out.relative_to(ROOT)),local_segment_passed=passed,from_reset=False));print('RESULT',json.dumps(report),flush=True)
 ledger['attempts'][-1].update(local_segment_passed=passed,end_time_s=float(env.data.time),failure=policy.failed or error);ledger_path.write_text(json.dumps(ledger,indent=2));return report

if __name__=='__main__':
 p=argparse.ArgumentParser();s=p.add_subparsers(dest='command',required=True);b=s.add_parser('cache');b.add_argument('episode',type=Path);b.add_argument('study',type=Path);b.add_argument('out',type=Path);b.add_argument('--time',type=float,required=True);r=s.add_parser('resume');r.add_argument('study',type=Path);r.add_argument('checkpoint',type=Path);r.add_argument('out',type=Path);r.add_argument('--stop-phase',required=True);r.add_argument('--max-seconds',type=float,default=20.);r.add_argument('--allow-suffix-edit',action='store_true');a=p.parse_args()
 if a.command=='cache':build(a.episode.resolve(),a.study.resolve(),a.out.resolve(),a.time)
 else:resume(a.study.resolve(),a.checkpoint.resolve(),a.out.resolve(),a.stop_phase,a.max_seconds,a.allow_suffix_edit)
