"""Collection identity, failure accounting and restart behavior."""
from copy import deepcopy
import json
from pathlib import Path
import pytest
from hri_benchmark import collection as c


def config():
    return dict(schema_version=1,collection_id='unit_pilot',adapter='fork_handover_v1',definition='tasks/test.json',seed=71,split='development',physics_attempts_per_case=1,sampling=dict(method='uniform',count=8,x_m=[-.03,.03],y_m=[-.02,.02],yaw_degrees=[-15,15]))


def test_seeded_resets_repeat_and_respect_declared_bounds():
    a=config();first=c.sample_cases(a)
    assert first==c.sample_cases(a)
    a['seed']+=1;assert first!=c.sample_cases(a)
    assert all(-.03<=r['translation_m'][0]<=.03 and -.02<=r['translation_m'][1]<=.02 and r['translation_m'][2]==0 and -15<=r['yaw_degrees']<=15 for r in first)


def test_duplicate_pose_under_different_name_or_full_turn_is_rejected():
    a=config();a['sampling']=dict(method='explicit',cases=[dict(id='a',translation_m=[0,0,0],yaw_degrees=0),dict(id='b',translation_m=[0,0,0],yaw_degrees=360)])
    with pytest.raises(ValueError,match='Duplicate initial state'):c.sample_cases(a)


@pytest.mark.parametrize('adapter',['walking','co_carry','fork_handover_v2'])
def test_unimplemented_task_cannot_be_silently_routed_to_fork(adapter):
    a=config();a['adapter']=adapter
    with pytest.raises(ValueError,match='Unsupported task'):c.sample_cases(a)


def test_vertical_reset_is_not_claimed_supported():
    a=config();a['sampling']=dict(method='explicit',cases=[dict(id='a',translation_m=[0,0,.1],yaw_degrees=0)])
    with pytest.raises(ValueError,match='horizontal'):c.sample_cases(a)


def test_cross_split_reset_leakage_rejected():
    with pytest.raises(ValueError,match='crosses'):
        c.ensure_split({'same'},'test',[dict(config=dict(split='train',collection_id='training'),cases=[dict(reset_group_id='same')])])
    c.ensure_split({'different'},'test',[dict(config=dict(split='train',collection_id='training'),cases=[dict(reset_group_id='same')])])


def test_reset_changes_pose_but_preserves_task_and_support_criteria():
    base=dict(planning=dict(initial_object_pose=dict(position=[.32,-.3,.88],quaternion_wxyz=[1,0,0,0]),max_physics_attempts=3,goal=dict(final_owner='human')),constraints=dict(adhesion=False))
    result=c.make_definition(base,dict(translation_m=[.003,0,0],yaw_degrees=2),1)
    assert result['planning']['initial_object_pose']['position']==[.323,-.3,.88]
    assert result['planning']['initial_object_pose']['quaternion_wxyz'][3]>0
    assert result['planning']['goal']==base['planning']['goal'] and result['constraints']==base['constraints']
    assert base['planning']['initial_object_pose']['position'][0]==.32


def test_completed_job_resume_revalidates_without_spawning(tmp_path,monkeypatch):
    case=dict(id='one',definition='cases/one/definition.json');folder=tmp_path/'cases/one';folder.mkdir(parents=True)
    c.atomic_json(folder/'status.json',dict(id='one',state='succeeded',attempts=[dict(result_file='result.json')]))
    c.atomic_json(tmp_path/'result.json',{})
    monkeypatch.setattr(c,'admit',lambda *a:dict(episode='verified'))
    monkeypatch.setattr(c.subprocess,'Popen',lambda *a,**k:pytest.fail('Must not start another simulation'))
    result=c.run_case(tmp_path,case,False,False,1)
    assert result['state']=='succeeded' and result['accepted']['episode']=='verified'


def test_resume_marks_changed_evidence_corrupt(tmp_path,monkeypatch):
    case=dict(id='one',definition='cases/one/definition.json');folder=tmp_path/'cases/one';folder.mkdir(parents=True)
    c.atomic_json(folder/'status.json',dict(id='one',state='succeeded',attempts=[dict(result_file='result.json')]))
    c.atomic_json(tmp_path/'result.json',{})
    def corrupted(*args):raise ValueError('Changed evidence')
    monkeypatch.setattr(c,'admit',corrupted)
    assert c.run_case(tmp_path,case,False,False,1)['state']=='corrupt'


def test_failed_job_is_not_silently_retried(tmp_path,monkeypatch):
    folder=tmp_path/'cases/one';folder.mkdir(parents=True)
    c.atomic_json(folder/'status.json',dict(id='one',state='failed',attempts=[]))
    monkeypatch.setattr(c.subprocess,'Popen',lambda *a,**k:pytest.fail('Unrequested retry'))
    assert c.run_case(tmp_path,dict(id='one',definition='cases/one/definition.json'),False,False,1)['state']=='failed'


def test_summary_keeps_unreachable_and_unattempted_resets(tmp_path):
    cases=[dict(id=x,definition=f'cases/{x}/definition.json',reset_group_id=x,requested_pose={}) for x in ['rejected','pending']]
    c.atomic_json(tmp_path/'cases/rejected/status.json',dict(state='failed',failure_stage='geometry_rejected',attempts=[{}]))
    result=c.summarize(tmp_path,dict(cases=cases,config=dict(split='development')))
    assert result['requested_resets']==2 and result['counts']['failed']==1 and result['counts']['pending']==1


def test_geometry_failure_and_physics_failure_are_distinct(tmp_path):
    path=tmp_path/'search.json';c.atomic_json(path,dict(selected=None,physics_attempts=[]))
    assert c.classify_failure(path,{})=='geometry_rejected'
    c.atomic_json(path,dict(selected=None,physics_attempts=[dict(passed=False)]))
    assert c.classify_failure(path,{})=='forecast_rejected'


def test_forecast_cannot_count_as_an_execution(tmp_path,monkeypatch):
    monkeypatch.setattr(c,'ROOT',tmp_path);ep=tmp_path/'demonstrations/forecast';ep.mkdir(parents=True)
    c.atomic_json(ep/'role.json',dict(not_execution=True))
    with pytest.raises(ValueError,match='Forecast'):
        c.admit(dict(full_handover_verified=True,episode=str(ep)),{},tmp_path/'unused')


def test_changed_collection_code_cannot_resume(tmp_path,monkeypatch):
    import sys
    sys.path.insert(0,str(c.ROOT/'scripts'))
    import fork_example
    a=config();a['sampling']['count']=1
    base=dict(task_id='test',candidate_file='candidate',receiver_file='receiver',planning=dict(initial_object_pose=dict(position=[0,0,0],quaternion_wxyz=[1,0,0,0]),max_physics_attempts=1))
    monkeypatch.setattr(c,'ROOT',tmp_path);monkeypatch.setattr(fork_example,'load_definition',lambda p:base)
    hashes={'candidate':'c','receiver':'r','controller':'one'}
    monkeypatch.setattr(c,'bindings',lambda p:hashes.copy())
    dest,original=c.prepare(a);assert c.prepare(a)[1]==original
    hashes['controller']='two'
    with pytest.raises(ValueError,match='code changed'):c.prepare(a)
