"""Bounded, auditable skill-improvement studies; no evaluator edits or hidden retries.

The coding agent proposes controller/grasp revisions offline. This harness freezes
physical criteria, runs fixed cases, diagnoses failures and admits only replayed
improvements. It does not train model weights or claim unattended code synthesis.
"""
from pathlib import Path
import hashlib,importlib.util,json,re,shutil,time
import xml.etree.ElementTree as ET
import fcntl
from .scene import ROOT

FROZEN=['tasks/h1_03_table_clearing.json','evaluations/h103_scene/scene.xml']

def frozen_inputs():
    # Freeze runtime/evaluation dependencies and referenced assets; the candidate
    # controller is the only replaceable runtime Python module in this study.
    paths=set(FROZEN)
    paths.update(str(p.relative_to(ROOT)) for p in (ROOT/'src/hri_benchmark').glob('*.py') if p.name!='h103_control.py')
    paths.update(str(p.relative_to(ROOT)) for p in (ROOT/'configs/dining_grips').glob('*.json'))
    for element in ET.parse(ROOT/'evaluations/h103_scene/scene.xml').iter():
        if element.get('file'):
            p=Path(element.get('file'))
            if not p.is_absolute():p=ROOT/'evaluations/h103_scene'/p
            paths.add(str(p.resolve()))
    return sorted(paths)

def paired_comparison(baseline, candidate, case_ids):
    before={x['case']:bool(x['passed']) for x in baseline}
    after={x['case']:bool(x['passed']) for x in candidate}
    complete=set(before)==set(case_ids)==set(after)
    improved=[c for c in case_ids if not before.get(c,False) and after.get(c,False)]
    regressed=[c for c in case_ids if before.get(c,False) and not after.get(c,False)]
    return dict(complete=complete,improved_cases=improved,regressed_cases=regressed,
                strict_improvement=bool(complete and improved and not regressed),
                all_cases_pass=bool(complete and all(after.values())))

def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write(path,value):Path(path).write_text(json.dumps(value,indent=2)+'\n')
def safe_name(value):
    if not re.fullmatch(r'[a-zA-Z0-9_-]+',value):raise ValueError('Use a simple revision name')
    return value

def create_study(out,budget=2,kind='cup',place=True):
    if kind not in ('cup','plate'):raise ValueError('Only implemented cup/plate components are supported')
    if budget<1:raise ValueError('A finite positive attempt budget is required')
    out=Path(out);out.mkdir(parents=True,exist_ok=False)
    cases=[dict(id='nominal',split='development',kind=kind,place=place,object_offset=[0,0,0]),dict(id='x_plus_3mm',split='validation',kind=kind,place=place,object_offset=[.003,0,0])]
    hashes={p:digest(ROOT/p) for p in frozen_inputs()}
    for p in hashes:
        # External assets are hash-bound without duplicating vendor meshes.
        if Path(p).is_absolute():continue
        target=out/'frozen'/p;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/p,target)
    study=dict(schema_version=2,task_id='H1-03',kind=kind,scope='cup_or_plate_skill_practice',full_task_collection_enabled=False,created_at_unix=time.time(),attempt_budget=budget,cases=cases,frozen_sha256=hashes,attempts=[],baseline_revision=None,baseline_case_ids=['nominal'],admitted_revisions=[],maximum_replays=budget,rules=['All requested attempts count, including exceptions and failures.','No task object attachments, friction changes, evaluator changes or weakened success thresholds.','A component pass does not establish complete H1-03 success.','All fixed cases and fresh replays must pass, with a strict paired improvement over the frozen baseline, before admission.','Code proposals come from the development agent; no runtime model call or weight training.'])
    write(out/'study.json',study);return study

def assert_frozen(study):
    if study.get('status','').startswith('invalidated'):raise ValueError('Study was invalidated; create a new study')
    changed=[p for p,h in study['frozen_sha256'].items() if digest(ROOT/p)!=h]
    if changed:raise ValueError('Frozen simulator/evaluator changed; start a new study: '+', '.join(changed))

def diagnose(report):
    failed=[k for k,v in report.get('checks',{}).items() if not v]
    advice=[]
    if 'valid_reset' in failed:advice.append('Repair pregrasp geometry and full-hand clearance before changing force.')
    if 'unsupported_retention' in failed:advice.append('Inspect opposing-finger contacts and relative slip; distinguish absent contact from insufficient support.')
    if 'grasp_force_bounded' in failed:advice.append('Correct penetration and contact ordering; reduce preload or use bounded feedback. Do not increase force limits.')
    if 'arm_speed_bounded' in failed:advice.append('Locate the first measured velocity spike; check contact loading and retime the path.')
    if 'upright_carry' in failed:advice.append('Increase supporting contact spread or change grasp family; replan object orientation.')
    if 'transport_retention' in failed:advice.append('Screen the complete loaded path for IK limits, tilt and contact loss; retime or reorient the grasp without moving the object directly.')
    if 'stable_cart_release' in failed:advice.append('Inspect support and clearance during lowering/release; use measured support before retreat.')
    return dict(failed_checks=failed,recommended_repairs=advice,full_task_success=report.get('full_task_success',False))

def evaluate_revision(out,name,candidate,effort=3.,controller_path=None,baseline=False):
    # A single writer owns the finite budget and immutable admission ledger.
    with (Path(out)/'.study.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        return _evaluate_revision(out,name,candidate,effort,controller_path,baseline)


def _evaluate_revision(out,name,candidate,effort=3.,controller_path=None,baseline=False):
    from .h103_practice import run,replay
    out=Path(out);name=safe_name(name);study=json.loads((out/'study.json').read_text());assert_frozen(study)
    if baseline and study['baseline_revision'] is not None:raise ValueError('Baseline is already frozen')
    if not baseline and study['baseline_revision'] is None:raise ValueError('Evaluate a baseline on the fixed cases first')
    selected_cases=[c for c in study['cases'] if not baseline or c['id'] in study['baseline_case_ids']]
    if study['attempt_budget']-len(study['attempts'])<len(selected_cases):raise ValueError('Insufficient budget for all fixed cases')
    dest=out/'revisions'/name;dest.mkdir(parents=True,exist_ok=False)
    controller_path=Path(controller_path or ROOT/'src/hri_benchmark/h103_control.py');shutil.copy2(controller_path,dest/'controller.py')
    write(dest/'candidate.json',candidate)
    module_name='hri_benchmark._candidate_'+name
    module=None
    revision=dict(name=name,candidate_sha256=digest(dest/'candidate.json'),controller_sha256=digest(dest/'controller.py'),effort_n=effort,case_results=[],admitted=False,scope='physical_manipulation_component',baseline=bool(baseline))
    write(dest/'revision.json',revision)
    for case in selected_cases:
        if len(study['attempts'])>=study['attempt_budget']:break
        assert_frozen(study)
        episode=dest/case['id'];attempt=dict(index=len(study['attempts']),revision=name,case=case['id'],split=case['split'],path=str(episode),status='running')
        study['attempts'].append(attempt);write(out/'study.json',study)
        try:
            if module is None:
                spec=importlib.util.spec_from_file_location(module_name,dest/'controller.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
            _,report=run(candidate,case=case,out=episode,effort=effort,controller=module.action)
            verified=replay(episode) if report['component_passed'] else None
            passed=bool(report['component_passed'] and verified and verified['passed'])
            attempt.update(status='passed' if passed else 'failed',component_passed=report['component_passed'],replay_passed=bool(verified and verified['passed']),diagnosis=diagnose(report))
        except Exception as exc:
            attempt.update(status='error',error=repr(exc));passed=False
        assert_frozen(study)
        revision['case_results'].append(dict(case=case['id'],passed=passed,path=str(episode)))
        write(out/'study.json',study);write(dest/'revision.json',revision)
        if not passed:
            write(dest/'repair_request.json',dict(revision=name,attempt=attempt,allowed_changes=['grasp proposal','controller and phase logic'],immutable=['evaluator','physics/materials','fixed case distribution'],remaining_attempts=study['attempt_budget']-len(study['attempts'])))
            if not baseline:break
    revision['validated_all_cases']=len(revision['case_results'])==len(selected_cases) and all(x['passed'] for x in revision['case_results'])
    if baseline:
        if len(revision['case_results'])!=len(selected_cases):raise ValueError('Incomplete baseline')
        study['baseline_revision']=name
    else:
        previous=json.loads((out/'revisions'/study['baseline_revision']/'revision.json').read_text())
        revision['paired_comparison']=paired_comparison(previous['case_results'],[r for r in revision['case_results'] if r['case'] in study['baseline_case_ids']],study['baseline_case_ids'])
        revision['admitted']=bool(revision['validated_all_cases'] and revision['paired_comparison']['strict_improvement'])
        if revision['admitted']:study['admitted_revisions'].append(name)
    write(dest/'revision.json',revision);write(out/'study.json',study)
    return revision

def summary(out):
    study=json.loads((Path(out)/'study.json').read_text());attempts=study['attempts']
    return dict(task_id=study['task_id'],scope=study['scope'],attempts=len(attempts),passed=sum(a['status']=='passed' for a in attempts),failed=sum(a['status'] in ('failed','error') for a in attempts),running=sum(a['status']=='running' for a in attempts),budget=study['attempt_budget'],verification_replays=sum(a.get('component_passed',False) for a in attempts),maximum_replays=study['maximum_replays'],baseline_revision=study['baseline_revision'],admitted_revisions=study['admitted_revisions'],full_task_collection_enabled=False)


def import_failed_baseline(out,episode):
    """Reuse an archived nominal failure only with an invariant failure witness.

    Old per-contact support filtering cannot affect a measured lift shortfall.
    This import cannot admit success or reclassify the archived force evidence.
    """
    import gzip
    from .h103_evaluation import LIMITS
    out=Path(out);episode=Path(episode).resolve()
    with (out/'.study.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        study=json.loads((out/'study.json').read_text());assert_frozen(study)
        if study['baseline_revision'] is not None:raise ValueError('Baseline already frozen')
        spec=json.loads((episode/'execution.json').read_text());report=json.loads((episode/'report.json').read_text())
        case=study['cases'][0];oldcase=spec['case']
        if any(oldcase.get(k)!=case[k] for k in ('kind','place')) or oldcase.get('object_offset',[0,0,0])!=case['object_offset']:raise ValueError('Baseline reset/task does not match nominal case')
        hashes=report['artifact_sha256']
        if any(digest(episode/p)!=h for p,h in hashes.items()):raise ValueError('Archived baseline artifacts changed')
        if digest(episode/'scene.xml')!=digest(ROOT/'evaluations/h103_scene/scene.xml'):raise ValueError('Baseline scene differs')
        sources=json.loads((episode/'source_sha256.json').read_text())
        for p in ('workcell_env.py','hand_control.py','dining_scene.py','dining_env.py','human.py','human_arm.py','dining_utensils.py'):
            key='src/hri_benchmark/'+p
            if sources.get(key)!=digest(ROOT/key):raise ValueError('Baseline runtime changed: '+key)
        with gzip.open(episode/'physics_audit.jsonl.gz','rt') as f:rows=[json.loads(line) for line in f]
        carried=[r for r in rows if 6.4<=r['contact_state_time']<=9.15]
        if len(rows)!=15000 or len(carried)<2749 or any(abs(r['time']-(i+1)*.001)>1e-8 for i,r in enumerate(rows)):raise ValueError('Incomplete baseline physics audit')
        minimum=min(r['target_measurement']['lift_m'] for r in carried)
        if minimum>=LIMITS['min_lift_m']:raise ValueError('No invariant transport-failure witness; rerun this baseline')
        name='archived_baseline';dest=out/'revisions'/name;dest.mkdir(parents=True,exist_ok=False)
        revision=dict(name=name,baseline=True,admitted=False,case_results=[dict(case='nominal',passed=False,path=str(episode))],evidence_reused=True,artifact_sha256=hashes,certified_failure=dict(check='transport_retention',minimum_lift_m=minimum,required_lift_m=LIMITS['min_lift_m'],note='Lift shortfall alone proves failure under the current predicate, independent of the archived support-filter bug. No archived success is admitted.'))
        write(dest/'revision.json',revision);study['baseline_revision']=name;study['reused_evidence']=[str(episode)];write(out/'study.json',study)
        return revision
