import copy
import json
import numpy as np
import pytest
from scipy.spatial.transform import Rotation as R
from hri_benchmark.scene import ROOT
from hri_benchmark.object_plan import retarget_candidate, resolve_inputs, validate_request, GraspTracker


def inputs():
    task=json.loads((ROOT/'tasks/fork_handover_anatomical.json').read_text())
    return json.loads((ROOT/task['candidate_file']).read_text()),json.loads((ROOT/task['receiver_file']).read_text()),task['planning']


def test_reset_rotation_preserves_object_relative_palm_and_vertical_approach():
    cs,_,request=inputs();base=copy.deepcopy(cs[0]);turn=R.from_euler('z',12,degrees=True)
    pose=dict(position=[.33,-.29,.88],quaternion_wxyz=turn.as_quat(scalar_first=True).tolist())
    c=retarget_candidate(base,pose)
    np.testing.assert_allclose(turn.inv().apply(np.asarray(c['palm_position'])-pose['position']),np.asarray(base['palm_position'])-base['position'],atol=1e-12)
    expected=turn*R.from_quat(base['palm_quaternion'],scalar_first=True)
    assert (R.from_quat(c['palm_quaternion'],scalar_first=True)*expected.inv()).magnitude()<1e-12
    np.testing.assert_allclose(c['approach_offset'],[0,0,.1],atol=1e-12)
    assert base==cs[0] and c['q']==base['q'] and c['closed_q']==base['closed_q']


def test_declared_search_cannot_silently_use_another_goal():
    cs,h,request=inputs()
    with pytest.raises(ValueError,match='outside'):
        resolve_inputs(cs,h,request,dict(candidate_index=0,handover_offset_m=[.02,0,0]))
    c,shifted=resolve_inputs(cs,h,request,dict(candidate_index=0,handover_offset_m=[0,0,.008]))
    np.testing.assert_allclose(np.asarray(shifted['wrist_goal'])-h['wrist_goal'],[0,0,.008])
    assert c['palm_position']==cs[0]['palm_position']


@pytest.mark.parametrize('change',[
    lambda r:r['initial_object_pose'].__setitem__('quaternion_wxyz',R.from_euler('x',5,degrees=True).as_quat(scalar_first=True).tolist()),
    lambda r:r['goal'].__setitem__('position_tolerance_m',1.),
    lambda r:r['goal'].__setitem__('final_owner','robot'),
    lambda r:r.__setitem__('max_physics_attempts',100),
    lambda r:r.__setitem__('handover_offsets_m',[[float('nan'),0,0]]),
])
def test_invalid_reset_goal_and_budget_fail_before_simulation(change):
    cs,_,request=inputs();change(request)
    with pytest.raises(ValueError):validate_request(request,len(cs))


def test_grasp_settling_deadband_preserves_nominal_transport():
    tracker=GraspTracker([.08,0,0],np.eye(3))
    result=tracker.update([.082,0,0],R.from_euler('y',14,degrees=True).as_matrix(),.02)
    assert result['grasp_correction_steps']==0
    np.testing.assert_array_equal(tracker.p,[.08,0,0])
    np.testing.assert_array_equal(tracker.rotation,np.eye(3))


def test_moderate_slip_has_bounded_correction_and_excessive_slip_fails():
    tracker=GraspTracker([.08,0,0],np.eye(3))
    target=R.from_euler('y',20,degrees=True).as_matrix()
    before=tracker.p.copy();result=tracker.update([.088,0,0],target,.02)
    assert result['grasp_correction_steps']==1
    assert np.linalg.norm(tracker.p-before)==pytest.approx(.0002)
    assert R.from_matrix(tracker.rotation).magnitude()==pytest.approx(.002)
    with pytest.raises(ValueError,match='envelope'):tracker.update([.10,0,0],target,.02)
    with pytest.raises(ValueError,match='envelope'):tracker.update([.08,0,0],R.from_euler('y',40,degrees=True).as_matrix(),.02)
