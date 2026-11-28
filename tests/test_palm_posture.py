import importlib.util
import numpy as np
from hri_benchmark.scene import ROOT

spec = importlib.util.spec_from_file_location('palm_audit', ROOT/'scripts/audit_palm_orientation.py')
palm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(palm)

def evidence(robot_angle, human_angle=25.):
    phases = {p: {'robot': {'max_deg': robot_angle}} for p in ('approach','close','lift','hold')}
    phases.update({p: {'human': {'max_deg': human_angle}} for p in ('human_retention','retreat')})
    return {'phases': phases}

def test_palm_direction_is_distinct_from_downward_travel():
    assert palm.angle_from_down(np.array([0.,0.,-1.])) == 0.
    assert palm.angle_from_down(np.array([1.,0.,0.])) == 90.
    assert not palm.design_checks(evidence(90.))['passed']

def test_full_design_requires_both_actors_and_retained_phase():
    assert palm.design_checks(evidence(1.))['passed']
    assert not palm.design_checks(evidence(1.,106.))['passed']
    missing = evidence(1.)
    del missing['phases']['human_retention']
    assert not palm.design_checks(missing)['passed']

def test_pickup_cannot_imply_a_receiver_posture():
    pickup = evidence(1.)
    del pickup['phases']['human_retention']
    del pickup['phases']['retreat']
    assert palm.design_checks(pickup, full=False)['passed']
    assert not palm.design_checks(pickup, full=True)['passed']
