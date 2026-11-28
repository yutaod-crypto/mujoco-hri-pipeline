import importlib.util
import json
from pathlib import Path
import pytest
from hri_benchmark.scene import ROOT

spec = importlib.util.spec_from_file_location('oracle_plan', ROOT/'scripts/oracle_fork_plan.py')
planner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(planner)


def prepared(tmp_path, monkeypatch):
    monkeypatch.setattr(planner, 'ROOT', tmp_path)
    monkeypatch.setattr(planner, 'CONTROL_FILES', [])
    for name in ('candidate.json','receiver.json'):
        (tmp_path/name).write_text('{}')
    definition = tmp_path/'task.json'
    definition.write_text(json.dumps(dict(candidate_file='candidate.json',receiver_file='receiver.json')))
    episode = tmp_path/'demonstrations/forecast'
    episode.mkdir(parents=True)
    (episode/'scene.xml').write_text('<mujoco/>')
    checks = episode/'handover_checks.json'
    checks.write_text(json.dumps(dict(passed=True,artifact_sha256={'scene.xml':planner.sha(episode/'scene.xml')})))
    plan = tmp_path/'plan.json'
    plan.write_text(json.dumps(dict(schema_version=1,track='state_oracle',
        input_sha256=planner.input_hashes(definition),source_sha256={},
        forecast_episode='demonstrations/forecast',forecast_checks_sha256=planner.sha(checks))))
    return plan, definition, episode


def test_changing_receiver_invalidates_plan(tmp_path,monkeypatch):
    plan, definition, _ = prepared(tmp_path,monkeypatch)
    planner.validate_plan(plan,definition)
    (tmp_path/'receiver.json').write_text('{"changed":true}')
    with pytest.raises(ValueError,match='inputs or control sources changed'):
        planner.validate_plan(plan,definition)


def test_changed_forecast_geometry_cannot_execute(tmp_path,monkeypatch):
    plan, definition, episode = prepared(tmp_path,monkeypatch)
    (episode/'scene.xml').write_text('<mujoco><worldbody/></mujoco>')
    with pytest.raises(ValueError,match='evidence changed'):
        planner.validate_plan(plan,definition)


def test_failed_forecast_cannot_execute(tmp_path,monkeypatch):
    plan, definition, episode = prepared(tmp_path,monkeypatch)
    checks=episode/'handover_checks.json';value=json.loads(checks.read_text());value['passed']=False
    checks.write_text(json.dumps(value));value=json.loads(plan.read_text());value['forecast_checks_sha256']=planner.sha(checks)
    plan.write_text(json.dumps(value))
    with pytest.raises(ValueError,match='did not pass'):
        planner.validate_plan(plan,definition)


def test_forecast_cannot_bind_a_different_current_controller(tmp_path,monkeypatch):
    monkeypatch.setattr(planner,'ROOT',tmp_path)
    monkeypatch.setattr(planner,'CONTROL_FILES',['scripts/receiving_hand.py'])
    (tmp_path/'scripts').mkdir();(tmp_path/'scripts/receiving_hand.py').write_text('new controller')
    episode=tmp_path/'forecast';episode.mkdir();(episode/'receiving_hand.py').write_text('old controller')
    with pytest.raises(ValueError,match='snapshot differs'):
        planner.verify_source_snapshot(episode)
    (episode/'receiving_hand.py').write_text('new controller')
    planner.verify_source_snapshot(episode)


def test_edited_selection_cannot_execute_against_another_forecast(tmp_path,monkeypatch):
    plan,definition,episode=prepared(tmp_path,monkeypatch)
    task=json.loads(definition.read_text());task['planning']={'enabled':True};definition.write_text(json.dumps(task))
    goal={'final_owner':'human'}
    selection={'candidate_index':0,'handover_offset_m':[0,0,0]}
    (episode/'execution.json').write_text(json.dumps(dict(selection=selection,planning={'goal':goal})))
    data=json.loads(plan.read_text());data.update(input_sha256=planner.input_hashes(definition),object_goal=goal,selection={'candidate_index':0,'handover_offset_m':[0,0,.008]})
    plan.write_text(json.dumps(data))
    with pytest.raises(ValueError,match='differs from the verified forecast'):
        planner.validate_plan(plan,definition)
