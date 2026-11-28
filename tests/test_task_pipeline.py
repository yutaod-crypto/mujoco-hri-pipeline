import copy
import json
from pathlib import Path
import pytest
from hri_benchmark.task_pipeline import DEFAULT_DEFINITION, preflight, validate_definition

@pytest.fixture
def spec():
    return json.loads(DEFAULT_DEFINITION.read_text())

def test_positioning_is_runnable_but_full_handover_is_blocked(spec):
    assert preflight(spec)['runnable']
    report=preflight(spec,'handover')
    assert report['definition_valid'] and not report['runnable']
    assert len(report['blockers']) >= 4

@pytest.mark.parametrize('key',['adhesion','object_attachments','object_pose_overrides','friction_inflation'])
def test_assisted_grasp_cannot_be_enabled(spec,key):
    spec['constraints'][key]=True
    assert not preflight(spec)['runnable']

def test_unknown_runtime_setting_is_not_ignored(spec):
    spec['execution']['sticky_fingers']=True
    assert validate_definition(spec)

def test_unsupported_object_needs_adapter(spec):
    spec['scene']['object_body']='package_0'
    assert not preflight(spec)['runnable']

def test_documented_claim_does_not_enable_missing_controller(spec):
    for phase in spec['phases']:phase['implementation']='complete'
    assert not preflight(spec,'handover')['runnable']

def test_release_cannot_precede_support_in_definition(spec):
    spec['phases'][4],spec['phases'][5]=spec['phases'][5],spec['phases'][4]
    assert validate_definition(spec)

@pytest.mark.parametrize('seconds',[0,1,float('nan'),float('inf'),10.001,True])
def test_invalid_recording_budget_rejected_before_simulation(spec,seconds):
    spec['execution']['seconds']=seconds
    assert not preflight(spec)['runnable']

def test_definition_recording_preserves_existing_replay_configuration(tmp_path,spec,monkeypatch):
    # Fail at scene construction: the exact definition must already be retained.
    from hri_benchmark import workcell_demo
    monkeypatch.setattr(workcell_demo,'ROOT',tmp_path)
    (tmp_path/'demonstrations').mkdir()
    def fail(*args,**kwargs):raise RuntimeError('deliberate scene build failure')
    monkeypatch.setattr(workcell_demo,'build_workcell',fail)
    with pytest.raises(RuntimeError,match='deliberate'):
        workcell_demo.record(**spec['execution'],render=False,task_definition=spec)
    out=next((tmp_path/'demonstrations').iterdir())
    assert json.loads((out/'task_definition.json').read_text())==spec
    config=json.loads((out/'execution.json').read_text())
    assert config['human_mode']=='held_receive'
    assert 'task_definition' not in config
