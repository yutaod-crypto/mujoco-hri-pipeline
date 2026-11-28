"""Exercise search admission/fallback rather than expensive dynamics in unit tests."""
import importlib.util
import json
import sys
import types
import pytest
from hri_benchmark.scene import ROOT

module_spec=importlib.util.spec_from_file_location('coordinated_search_test',ROOT/'scripts/coordinated_fork_search.py')
search_module=importlib.util.module_from_spec(module_spec);module_spec.loader.exec_module(search_module)


def fake_search(tmp_path,monkeypatch,budget):
    monkeypatch.setattr(search_module,'ROOT',tmp_path)
    (tmp_path/'demonstrations').mkdir()
    created=[];executed=[]
    def prepare(*args,selection,**kwargs):
        p=tmp_path/'demonstrations'/str(len(created));p.mkdir()
        (p/'execution.json').write_text(json.dumps({'candidate':selection}))
        created.append(p);return p
    def run(*args,prepared,**kwargs):executed.append(prepared)
    monkeypatch.setitem(sys.modules,'fork_handover',types.SimpleNamespace(prepare=prepare,setup=lambda *args:None,run=run))
    monkeypatch.setattr(search_module,'screen_configuration',lambda *args:dict(passed=True,robot_joint_path_travel_rad=1.))
    spec=dict(candidate_file='grasp.json',receiver_file='human.json',seconds=44.,planning=dict(grasp_indices=[0],handover_offsets_m=[[0,0,0],[0,0,.008],[0,.008,0]],max_physics_attempts=budget))
    return spec,created,executed


def test_rejected_physics_proposal_is_archived_and_next_candidate_tried(tmp_path,monkeypatch):
    spec,created,executed=fake_search(tmp_path,monkeypatch,2)
    selected=search_module.search(spec,lambda episode,render:episode.name=='1')
    assert len(created)==3 and executed==created[:2] and selected==created[1]
    report=json.loads(next((tmp_path/'plans').glob('search_*.json')).read_text())
    assert [a['passed'] for a in report['physics_attempts']]==[False,True]
    assert report['selected']['episode']=='demonstrations/1'
    assert (selected/'task_definition.json').is_file()


def test_exhausted_budget_never_promotes_a_geometry_only_proposal(tmp_path,monkeypatch):
    spec,created,executed=fake_search(tmp_path,monkeypatch,1)
    with pytest.raises(ValueError,match='No verified proposal'):
        search_module.search(spec,lambda episode,render:False)
    assert len(executed)==1
    report=json.loads(next((tmp_path/'plans').glob('search_*.json')).read_text())
    assert report['selected'] is None and len(report['physics_attempts'])==1
