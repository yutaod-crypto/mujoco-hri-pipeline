"""Run the complete, explicit fork example pipeline, then admit only audited results."""
import argparse,hashlib,json,math,subprocess,sys
from pathlib import Path
from hri_benchmark.scene import ROOT

DEFINITION=ROOT/'tasks/fork_handover_anatomical.json'
PHASES=['pickup','present_handle','human_grip','human_take_load','robot_release','human_retention','retreat','complete']

def load_definition(path):
 spec=json.loads(Path(path).read_text())
 expected={'schema_version','task_id','title','controller','candidate_file','candidate_index','receiver_file','seconds','constraints','phases','phase_semantics','data','limitations','research','human_review'}
 if not isinstance(spec,dict) or set(spec)-{'planning'}!=expected:raise ValueError('Missing or unknown definition fields')
 if spec.get('schema_version')!=1 or spec.get('controller')!='scripts/fork_handover.py':raise ValueError('Unsupported fork controller definition')
 if [r['id'] for r in spec['phases']]!=PHASES:raise ValueError('Invalid transfer ordering')
 if any(spec['constraints'].get(k) is not False for k in ['adhesion','object_attachments','object_pose_overrides','friction_inflation']):raise ValueError('Assisted object dynamics are not permitted')
 duration=spec['seconds']
 if type(duration) not in (int,float) or not math.isfinite(duration) or not 40<=duration<=120 or abs(duration/.02-round(duration/.02))>1e-8:raise ValueError('Budget must be 40–120 seconds, in 20 ms increments')
 for k in ['candidate_file','receiver_file']:
  p=(ROOT/spec[k]).resolve()
  if not p.is_relative_to(ROOT) or not p.is_file():raise ValueError(f'Invalid {k}')
 candidates=json.loads((ROOT/spec['candidate_file']).read_text());index=spec['candidate_index']
 if type(index) is not int or not 0<=index<len(candidates):raise ValueError('Invalid candidate index')
 if 'planning' in spec:
  from hri_benchmark.object_plan import validate_request
  validate_request(spec['planning'],len(candidates))
 return spec

def command(script,episode):
 subprocess.run([sys.executable,str(ROOT/'scripts'/script),str(episode)],check=True,cwd=ROOT)

def verify(episode,render,update_review=True):
 from fork_handover import replay
 replay(episode)
 command('audit_human_motion.py',episode)
 command('check_fork_handover.py',episode)
 command('audit_grasp_contacts.py',episode)
 command('audit_trajectory_pauses.py',episode)
 from audit_palm_orientation import audit, design_checks
 posture=audit(episode);posture['design_checks']=design_checks(posture)
 evidence=ROOT/'docs/evidence'/(episode.name+'_palm_orientation.json');evidence.parent.mkdir(parents=True,exist_ok=True);evidence.write_text(json.dumps(posture,indent=2))
 recorded=json.loads((episode/'task_definition.json').read_text()) if (episode/'task_definition.json').exists() else {}
 if recorded.get('constraints',{}).get('palm_down') and not posture['design_checks']['passed']:raise ValueError('Recorded palm posture fails the task design limits')
 if recorded.get('constraints',{}).get('robot_pickup_palm_down') and not design_checks(posture,full=False)['passed']:raise ValueError('Robot pickup palm is not down')
 if render:
  command('export_human_arm_state.py',episode)
  command('render_handover.py',episode)
  command('compress_preview.py',episode)
  command('extract_pickup_preview.py',episode)
  command('render_human_motion.py',episode)
  command('export_robot_cameras.py',episode)
  command('check_robot_views.py',episode)
 if update_review:
  from hri_benchmark.review import build_review
  build_review(ROOT)
 return json.loads((episode/'handover_checks.json').read_text())['passed']

def execute(a):
 spec=load_definition(a.definition)
 verifier=lambda episode,render:verify(episode,render,update_review=not a.no_review)
 if a.stage=='validate':print(json.dumps(dict(valid=True,task=spec['task_id'],definition=str(a.definition),full_manual_H2_02=False),indent=2));return 0
 plan=None;plan_path=a.plan
 if a.stage in ('plan','run'):
  from fork_handover import run
  from oracle_fork_plan import export_plan,validate_plan
  if a.stage=='plan' or plan_path is None:
   if spec.get('planning'):
    from coordinated_fork_search import search
    forecast=search(spec,verifier,report_path=a.search_record)
   else:
    forecast=run(ROOT/spec['candidate_file'],spec['candidate_index'],receiver_file=ROOT/spec['receiver_file'],seconds=spec['seconds'])
    (forecast/'task_definition.json').write_text(json.dumps(spec,indent=2))
    (forecast/'role.json').write_text(json.dumps(dict(role='oracle_forecast',not_execution=True)))
    if not verifier(forecast,False):raise ValueError('Forecast failed; execution was not started')
   plan_path=ROOT/'plans'/(forecast.name+'.json')
   export_plan(forecast,a.definition,plan_path)
  plan=validate_plan(plan_path,a.definition)
  if a.stage=='plan':print(json.dumps(dict(plan=str(plan_path),forecast=plan['forecast_episode'],passed=True),indent=2));return 0
  episode=run(ROOT/spec['candidate_file'],spec['candidate_index'],receiver_file=ROOT/spec['receiver_file'],seconds=spec['seconds'],planning=spec.get('planning'),selection=plan.get('selection'))
  (episode/'task_definition.json').write_text(json.dumps(spec,indent=2))
  from oracle_fork_plan import compare_execution
  (episode/'plan_comparison.json').write_text(json.dumps(dict(plan=str(plan_path),plan_sha256=hashlib.sha256(plan_path.read_bytes()).hexdigest(),**compare_execution(plan,episode)),indent=2))
 else:
  if a.episode is None:raise ValueError('An episode is required for verify or review')
  episode=a.episode.resolve()
  if not episode.is_relative_to(ROOT/'demonstrations'):raise ValueError('Episode must be in the project demonstrations directory')
 if a.stage=='review':
  from hri_benchmark.review import eligibility,build_review,pickup_excerpt_valid
  valid,reason=eligibility(episode)
  if not valid:raise ValueError(reason)
  selection=json.loads((ROOT/'configs/review_examples.json').read_text());selection['handover']=episode.name
  if pickup_excerpt_valid(episode):selection['pickup']=episode.name
  (ROOT/'configs/review_examples.json').write_text(json.dumps(selection,indent=2));build_review(ROOT);print(ROOT/'review.html');return 0
 result=dict(episode=str(episode),definition_sha256=hashlib.sha256(a.definition.read_bytes()).hexdigest(),full_handover_verified=False,manual_H2_02_complete=False,human_review='pending')
 try:result['full_handover_verified']=verifier(episode,not a.no_render)
 except Exception as exc:
  result['evaluation_error']=repr(exc)
  checks=episode/'handover_checks.json'
  if checks.exists():result['full_handover_verified']=json.loads(checks.read_text()).get('passed') is True
 (episode/'pipeline_result.json').write_text(json.dumps(result,indent=2))
 if a.result_file:save_result(a.result_file,result)
 print(json.dumps(result,indent=2));return 0 if result['full_handover_verified'] and not result.get('evaluation_error') else 1

def save_result(path,result):
 path.parent.mkdir(parents=True,exist_ok=True)
 temporary=path.with_suffix('.tmp');temporary.write_text(json.dumps(result,indent=2)+'\n');temporary.replace(path)

def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('stage',choices=['validate','plan','run','verify','review']);p.add_argument('episode',nargs='?',type=Path)
 p.add_argument('--definition',type=Path,default=DEFINITION);p.add_argument('--no-render',action='store_true')
 p.add_argument('--plan',type=Path,help='Validated oracle forecast to execute; run creates one if omitted')
 p.add_argument('--no-review',action='store_true',help='Do not rebuild the shared review during batch collection')
 p.add_argument('--result-file',type=Path,help='Atomic machine-readable run/verify result, including failures')
 p.add_argument('--search-record',type=Path,help='Unique in-project path for this job search record')
 a=p.parse_args()
 for name in ('result_file','search_record'):
  value=getattr(a,name)
  if value:
   value=value.resolve()
   if not value.is_relative_to(ROOT):p.error(name+' must be inside the project')
   if value.exists():p.error(name+' already exists; use a new attempt directory')
   setattr(a,name,value)
 if a.result_file and a.stage not in ('run','verify'):p.error('--result-file is for run/verify')
 try:return execute(a)
 except Exception as exc:
  if not a.result_file:raise
  result=dict(full_handover_verified=False,evaluation_error=repr(exc),definition=str(a.definition),search_record=str(a.search_record) if a.search_record else None,human_review='pending')
  save_result(a.result_file,result);print(json.dumps(result,indent=2));return 1

if __name__=='__main__':raise SystemExit(main())
