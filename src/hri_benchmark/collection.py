"""Versioned, resumable reset collection for the implemented fork adapter.

Parallel workers launch independent simulator processes. No worker selects review
media. A forecast is never counted as an executed demonstration.
"""
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from copy import deepcopy
import fcntl
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import signal
import subprocess
import sys
import time
import uuid

from .scene import ROOT


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def file_hash(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):h.update(block)
    return h.hexdigest()


def read(path):return json.loads(Path(path).read_text())


def atomic_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    temp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');temp.replace(path)


@contextmanager
def lock(path):
    with Path(path).open('a') as stream:
        try:fcntl.flock(stream,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise ValueError('Another collector holds '+str(path)) from None
        try:yield
        finally:fcntl.flock(stream,fcntl.LOCK_UN)


def safe_name(value):
    return isinstance(value,str) and re.fullmatch(r'[a-z0-9][a-z0-9_-]{0,79}',value) is not None


def sample_cases(config):
    expected={'schema_version','collection_id','adapter','definition','seed','split','sampling','physics_attempts_per_case'}
    if set(config)!=expected or config['schema_version']!=1:raise ValueError('Unknown or missing collection fields')
    if config['adapter']!='fork_handover_v1':raise ValueError('Unsupported task adapter; locomotion and co-manipulation are not implemented')
    if not safe_name(config['collection_id']):raise ValueError('Invalid collection ID')
    if type(config['seed']) is not int:raise ValueError('Seed must be an integer')
    if config['split'] not in ('development','train','validation','test'):raise ValueError('Invalid split')
    if type(config['physics_attempts_per_case']) is not int or not 1<=config['physics_attempts_per_case']<=10:raise ValueError('Invalid search budget')
    sampling=config['sampling'];rng=random.Random(config['seed'])
    if sampling.get('method')=='explicit' and set(sampling)=={'method','cases'}:
        cases=deepcopy(sampling['cases'])
    elif sampling.get('method')=='uniform' and set(sampling)=={'method','count','x_m','y_m','yaw_degrees'}:
        if type(sampling['count']) is not int or not 1<=sampling['count']<=10000:raise ValueError('Sample count must be 1–10000')
        for key in ('x_m','y_m','yaw_degrees'):
            v=sampling[key]
            if not isinstance(v,list) or len(v)!=2 or not all(type(x) in (int,float) and math.isfinite(x) for x in v) or v[0]>v[1]:raise ValueError('Invalid sampling interval '+key)
        cases=[dict(id=f'reset_{i:05d}',translation_m=[rng.uniform(*sampling['x_m']),rng.uniform(*sampling['y_m']),0.],yaw_degrees=rng.uniform(*sampling['yaw_degrees'])) for i in range(sampling['count'])]
    else:raise ValueError('Unknown sampler or fields')
    if not isinstance(cases,list) or not 1<=len(cases)<=10000:raise ValueError('Expected 1–10000 reset cases')
    names=set();poses=set()
    for case in cases:
        if set(case)!={'id','translation_m','yaw_degrees'} or not safe_name(case['id']) or case['id'] in names:raise ValueError('Invalid or duplicate reset ID')
        xyz=case['translation_m'];yaw=case['yaw_degrees']
        if not isinstance(xyz,list) or len(xyz)!=3 or not all(type(x) in (int,float) and math.isfinite(x) for x in xyz) or xyz[2]!=0:raise ValueError('This sampler supports horizontal XY/yaw resets only')
        if type(yaw) not in (int,float) or not math.isfinite(yaw):raise ValueError('Invalid reset yaw')
        case['yaw_degrees']=round((yaw+180)%360-180,10)
        key=tuple(round(float(x),10) for x in xyz)+(case['yaw_degrees'],)
        if key in poses:raise ValueError('Duplicate initial state; repeated seeds are not reset diversity')
        names.add(case['id']);poses.add(key)
    return cases


def make_definition(base,case,budget):
    from scipy.spatial.transform import Rotation
    spec=deepcopy(base);pose=spec['planning']['initial_object_pose']
    pose['position']=[a+b for a,b in zip(pose['position'],case['translation_m'])]
    q=(Rotation.from_euler('z',case['yaw_degrees'],degrees=True)*Rotation.from_quat(pose['quaternion_wxyz'],scalar_first=True)).as_quat(scalar_first=True)
    if q[0]<0:q=-q
    pose['quaternion_wxyz']=q.tolist();spec['planning']['max_physics_attempts']=budget
    return spec


def bindings(definition):
    # Reuse the oracle's exact controller/input binding, and bind the collection
    # and evaluation code too. Resume under changed code requires a new collection.
    sys.path.insert(0,str(ROOT/'scripts'))
    from oracle_fork_plan import input_hashes,source_hashes
    extra=['src/hri_benchmark/collection.py','scripts/collect_hri.py','scripts/fork_example.py','scripts/check_fork_handover.py','scripts/audit_human_motion.py','scripts/audit_palm_orientation.py','scripts/audit_grasp_contacts.py','scripts/audit_trajectory_pauses.py']
    return {**input_hashes(definition),**source_hashes(),**{n:file_hash(ROOT/n) for n in extra}}


def ensure_split(groups,split,manifests):
    for manifest in manifests:
        if manifest['config']['split']!=split and groups.intersection(c['reset_group_id'] for c in manifest['cases']):
            raise ValueError('Identical reset group crosses dataset splits: '+manifest['config']['collection_id'])


def prepare(config):
    cases=sample_cases(config);definition=(ROOT/config['definition']).resolve()
    if not definition.is_relative_to(ROOT):raise ValueError('Definition must be inside the project')
    sys.path.insert(0,str(ROOT/'scripts'))
    from fork_example import load_definition
    base=load_definition(definition)
    if 'planning' not in base:raise ValueError('An object-goal planning declaration is required')
    bound=bindings(definition);collections=ROOT/'collections';collections.mkdir(exist_ok=True)
    destination=collections/config['collection_id']
    with lock(collections/'.registry.lock'):
        if (destination/'manifest.json').exists():
            manifest=read(destination/'manifest.json')
            if manifest['config']!=config or manifest['bindings']!=bound:raise ValueError('Collection inputs or code changed; create a new collection ID')
            for case in manifest['cases']:
                if file_hash(destination/case['definition'])!=case['definition_sha256']:raise ValueError('Frozen reset definition was changed')
            return destination,manifest
        if destination.exists():raise ValueError('Incomplete collection directory; preserve it and use a new ID')
        rows=[];specs=[]
        for case in cases:
            spec=make_definition(base,case,config['physics_attempts_per_case'])
            group=digest(dict(task=base['task_id'],pose={k:[round(float(x),10) for x in v] for k,v in spec['planning']['initial_object_pose'].items()},candidate_sha=bound[base['candidate_file']],receiver_sha=bound[base['receiver_file']]))
            rows.append(dict(**case,reset_group_id=group,definition='cases/'+case['id']+'/definition.json',requested_pose=spec['planning']['initial_object_pose']))
            specs.append(spec)
        ensure_split({c['reset_group_id'] for c in rows},config['split'],[read(p) for p in collections.glob('*/manifest.json')])
        destination.mkdir()
        for row,spec in zip(rows,specs):
            atomic_json(destination/row['definition'],spec);row['definition_sha256']=file_hash(destination/row['definition'])
        manifest=dict(schema_version=1,config=config,bindings=bound,cases=rows,capabilities=dict(robot='anchored_g1_w01',human='scripted_kinematic_anatomical_receiver',object_reset='horizontal_fork_on_retargeted_rests',policy='known_receiver_state_oracle'),human_review='pending')
        atomic_json(destination/'manifest.json',manifest)
    return destination,manifest


def admit(result,case,definition):
    if result.get('full_handover_verified') is not True or result.get('evaluation_error'):raise ValueError('Pipeline did not fully verify')
    ep=Path(result['episode']).resolve()
    if not ep.is_relative_to(ROOT/'demonstrations'):raise ValueError('Execution outside demonstrations')
    if (ep/'role.json').exists() and read(ep/'role.json').get('not_execution'):raise ValueError('Forecast cannot be a collected execution')
    if read(ep/'task_definition.json')!=read(definition):raise ValueError('Execution definition differs from sampled reset')
    if result.get('definition_sha256')!=file_hash(definition):raise ValueError('Execution definition hash changed')
    from .review import REQUIRED_CHECKS,human_motion_eligibility
    checks=read(ep/'handover_checks.json')
    if any(checks.get(k) is not True for k in (*REQUIRED_CHECKS,'declared_object_goal','passed','fresh_replay')):raise ValueError('Incomplete independent checks')
    required={'scene.xml','trajectory.h5','execution.json','source.py','events.json','replay.json','report.json'}
    if not required.issubset(checks.get('artifact_sha256',{})):raise ValueError('Incomplete evidence hashes')
    for n,h in checks['artifact_sha256'].items():
        p=(ep/n).resolve()
        if not p.is_relative_to(ep) or file_hash(p)!=h:raise ValueError('Changed physical evidence: '+n)
    valid,reason=human_motion_eligibility(ep)
    if not valid:raise ValueError(reason)
    comparison=read(ep/'plan_comparison.json');plan=Path(comparison['plan']).resolve()
    if not plan.is_relative_to(ROOT/'plans') or file_hash(plan)!=comparison['plan_sha256']:raise ValueError('Bound forecast changed')
    if not comparison['model_matches_forecast'] or comparison['missing_phases'] or comparison['maximum_phase_time_error_s']>1e-8:raise ValueError('Fresh execution differs from deterministic forecast')
    with gzip.open(ep/'oracle_observations.jsonl.gz','rt') as stream:initial=json.loads(next(stream))['bodies']['fork']
    report=read(ep/'report.json')
    return dict(episode=str(ep.relative_to(ROOT)),duration_s=report['duration_s'],actual_initial_pose=dict(position=initial['position'],quaternion_wxyz=initial['quaternion_wxyz']),definition_sha256=case['definition_sha256'],handover_checks_sha256=file_hash(ep/'handover_checks.json'),human_motion_checks_sha256=file_hash(ep/'human_motion_checks.json'),forecast=read(plan)['forecast_episode'],physical_checks_passed=True,human_motion_passed=True,exact_replay=read(ep/'replay.json'),cameras_exported=(ep/'camera_checks.json').exists(),human_review='pending')


def process_token(pid):
    try:return Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()[19]
    except (OSError,IndexError):return None


def classify_failure(search,result):
    if search.exists():
        data=read(search)
        if data.get('selected') is None:
            return 'forecast_rejected' if data.get('physics_attempts') else 'geometry_rejected'
    return 'execution_failed' if result.get('episode') else 'pipeline_error'


def run_case(destination,case,render,retry_failed,timeout_s):
    case_dir=destination/Path(case['definition']).parent;status_path=case_dir/'status.json'
    status=read(status_path) if status_path.exists() else dict(id=case['id'],state='pending',attempts=[])
    if status['state']=='succeeded':
        attempt=status['attempts'][-1]
        try:status['accepted']=admit(read(destination/attempt['result_file']),case,destination/case['definition'])
        except (ValueError,OSError,KeyError) as exc:status.update(state='corrupt',error=str(exc));atomic_json(status_path,status)
        return status
    if status['state'] in ('failed','corrupt') and not retry_failed:return status
    if status['attempts']:
        previous=status['attempts'][-1]
        if previous.get('pid') and process_token(previous['pid'])==previous.get('process_token'):raise ValueError('A previous worker is still running for '+case['id'])
        if status['state']=='running':
            # Preserve an interrupted attempt; a completed child can be recovered.
            result_path=destination/previous['result_file']
            if result_path.exists():
                try:
                    status['accepted']=admit(read(result_path),case,destination/case['definition']);status['state']='succeeded';atomic_json(status_path,status);return status
                except (ValueError,OSError,KeyError):pass
            previous['state']='interrupted'
    attempt_index=len(status['attempts'])+1
    folder=case_dir/f'attempt_{attempt_index:03d}';folder.mkdir()
    result_path=folder/'result.json';search=ROOT/'plans'/f"collection_{destination.name}_{case['id']}_{attempt_index:03d}.json"
    attempt=dict(index=attempt_index,state='running',result_file=str(result_path.relative_to(destination)),log=str((folder/'run.log').relative_to(destination)),search_record=str(search.relative_to(ROOT)),render_requested=render)
    status.update(state='running');status['attempts'].append(attempt);atomic_json(status_path,status)
    cmd=[sys.executable,str(ROOT/'scripts/fork_example.py'),'run','--definition',str(destination/case['definition']),'--no-review','--result-file',str(result_path),'--search-record',str(search)]
    if not render:cmd.append('--no-render')
    started=time.monotonic()
    try:
        with (folder/'run.log').open('w') as log:
            process=subprocess.Popen(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,start_new_session=True,env={**os.environ,'OPENBLAS_NUM_THREADS':'1','PYTHONDONTWRITEBYTECODE':'1','MUJOCO_GL':'egl'})
            attempt.update(pid=process.pid,process_token=process_token(process.pid));atomic_json(status_path,status)
            try:attempt['returncode']=process.wait(timeout=timeout_s)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid,signal.SIGTERM)
                try:process.wait(timeout=10)
                except subprocess.TimeoutExpired:os.killpg(process.pid,signal.SIGKILL);process.wait()
                attempt.update(returncode=-1,error='Wall-clock job timeout')
        result=read(result_path) if result_path.exists() else {}
        if attempt['returncode']==0:
            status['accepted']=admit(result,case,destination/case['definition']);status['state']='succeeded';status.pop('error',None);status.pop('failure_stage',None)
        else:status.update(state='failed',failure_stage=classify_failure(search,result),error=result.get('evaluation_error',attempt.get('error','Child exited without a result')))
    except (ValueError,OSError,KeyError) as exc:status.update(state='failed',failure_stage='admission_error',error=repr(exc))
    attempt.update(state=status['state'],wall_seconds=time.monotonic()-started);atomic_json(status_path,status)
    return status


def summarize(destination,manifest):
    rows=[]
    for case in manifest['cases']:
        p=destination/Path(case['definition']).parent/'status.json';s=read(p) if p.exists() else dict(state='pending',attempts=[])
        rows.append(dict(id=case['id'],reset_group_id=case['reset_group_id'],requested_pose=case['requested_pose'],state=s['state'],attempt_count=len(s['attempts']),failure_stage=s.get('failure_stage'),error=s.get('error'),accepted=s.get('accepted')))
    counts={k:sum(r['state']==k for r in rows) for k in ('pending','running','succeeded','failed','corrupt')}
    result=dict(schema_version=1,collection=destination.name,split=manifest['config']['split'],requested_resets=len(rows),counts=counts,cases=rows,scope='Fixed-budget development collection; rejected resets remain in the denominator. Accepted state/action episodes need camera export before image-policy training. No held-out robustness claim.',human_review='pending')
    atomic_json(destination/'summary.json',result)
    return result


def collect(config,workers=1,limit=None,render=False,retry_failed=False,timeout_s=1800):
    if not 1<=workers<=8:raise ValueError('Use 1–8 independent workers')
    destination,manifest=prepare(config)
    if shutil.disk_usage(destination).free < workers*(2 if render else .5)*1024**3:raise ValueError('Insufficient free storage for requested workers; export fewer modalities or free space')
    with lock(destination/'.runner.lock'):
        selected=manifest['cases'] if limit is None else manifest['cases'][:limit]
        if limit is not None and limit<1:raise ValueError('Limit must be positive')
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures={pool.submit(run_case,destination,c,render,retry_failed,timeout_s):c for c in selected}
            for future in as_completed(futures):
                status=future.result();summarize(destination,manifest)
                print(json.dumps(dict(case=status['id'],state=status['state'],episode=status.get('accepted',{}).get('episode'),failure_stage=status.get('failure_stage'))),flush=True)
        result=summarize(destination,manifest)
    return destination,result
