from copy import deepcopy
from hri_benchmark.checkpoints import compatible_suffix


def test_design_metadata_does_not_change_controller_prefix():
    old=dict(reset_arm={'left':[0]*7},base_plan={'grasp':'fixed'},phases=[dict(name='reach',duration=1),dict(name='lift',duration=1)],path=[dict(phase='reach',u=0),dict(phase='lift',u=0)])
    new=deepcopy(old);new['motion_design']={'required':True};new['motion_quality_gate']={'required':True};new['path'][1]['u']=.5
    assert compatible_suffix(old,new,0)
    new['reset_arm']['left'][0]=1
    assert not compatible_suffix(old,new,0)
    new=deepcopy(old);new['path'][0]['u']=.5
    assert not compatible_suffix(old,new,0)
    new=deepcopy(old);new['terminal_arm']={'left':[0]*7}
    assert not compatible_suffix(old,new,0)
