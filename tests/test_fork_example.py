import copy,importlib.util,json
from pathlib import Path
import pytest
from hri_benchmark.scene import ROOT
spec=importlib.util.spec_from_file_location('fork_example',ROOT/'scripts/fork_example.py')
example=importlib.util.module_from_spec(spec);spec.loader.exec_module(example)

def definition(tmp_path,change):
 value=json.loads(example.DEFINITION.read_text());change(value)
 path=tmp_path/'definition.json';path.write_text(json.dumps(value));return path

def test_current_full_example_definition_is_executable():
 assert example.load_definition(example.DEFINITION)['candidate_index']==0

@pytest.mark.parametrize('key',['adhesion','object_attachments','object_pose_overrides','friction_inflation'])
def test_full_example_refuses_assistance(tmp_path,key):
 path=definition(tmp_path,lambda s:s['constraints'].__setitem__(key,True))
 with pytest.raises(ValueError,match='Assisted'):example.load_definition(path)

def test_unknown_control_setting_is_rejected(tmp_path):
 path=definition(tmp_path,lambda s:s.__setitem__('sticky_fingertips',True))
 with pytest.raises(ValueError,match='unknown'):example.load_definition(path)

def test_support_must_precede_release_in_full_definition(tmp_path):
 def change(s):s['phases'][3],s['phases'][4]=s['phases'][4],s['phases'][3]
 with pytest.raises(ValueError,match='ordering'):example.load_definition(definition(tmp_path,change))

def test_receiver_config_cannot_escape_project(tmp_path):
 path=definition(tmp_path,lambda s:s.__setitem__('receiver_file',str(tmp_path/'foreign.json')))
 with pytest.raises(ValueError,match='receiver_file'):example.load_definition(path)
