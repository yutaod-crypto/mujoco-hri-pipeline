import pytest
from hri_benchmark.grasp_wrench import required_normal_load


def test_symmetric_friction_grasp_matches_weight_balance():
    result=required_normal_load([[-.04,0,0],[.04,0,0]],[[-1,0,0],[1,0,0]],[0,0,0],.1)
    assert result['feasible']
    assert result['minimum_peak_normal_force_n']==pytest.approx(.1*9.81/(2*.6))


def test_one_side_normal_cannot_balance_horizontal_force():
    result=required_normal_load([[-.04,0,0]],[[-1,0,0]],[0,0,0],.1)
    assert not result['feasible']


def test_degenerate_normal_is_rejected():
    with pytest.raises(ValueError):required_normal_load([[0,0,0]],[[0,0,0]],[0,0,0],.1)


def test_allocated_contact_vectors_balance_gravity_and_moment():
    import numpy as np
    points=np.array([[-.093,0,.028],[-.075,.014,.016],[-.075,-.014,.016]])
    center=np.array([0,0,.008])
    result=required_normal_load(points,[[.47,0,.883],[-.47,.08,-.883],[-.47,-.08,-.883]],center,.1)
    assert result['feasible']
    forces=np.array(result['contact_force_world_n'])
    np.testing.assert_allclose(forces.sum(0),[0,0,.981],atol=1e-8)
    np.testing.assert_allclose(np.cross(points-center,forces).sum(0),[0,0,0],atol=1e-8)
