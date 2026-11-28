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


def test_internal_preload_and_contact_capacity_preserve_wrench_balance():
    import numpy as np
    args=([[-.04,0,0],[.04,0,0]],[[-1,0,0],[1,0,0]],[0,0,0],.1)
    result=required_normal_load(*args,minimum_normal_n=[2,2],maximum_normal_n=[3,3])
    assert result['feasible']
    assert min(result['normal_force_n'])>=2-1e-8
    np.testing.assert_allclose(np.sum(result['contact_force_world_n'],axis=0),[0,0,.981],atol=1e-8)
    assert not required_normal_load(*args,maximum_normal_n=[.5,.5])['feasible']
    with pytest.raises(ValueError,match='normal bounds'):
        required_normal_load(*args,minimum_normal_n=[-1,2])


def test_measured_finger_contacts_use_object_outward_normal_and_force_sign():
    import mujoco
    import numpy as np
    from hri_benchmark.contact_grasp import contact_centroids
    m=mujoco.MjModel.from_xml_string('''<mujoco><option gravity="0 0 0"/>
      <worldbody><body name="dish_returned_plate"><freejoint/><geom size=".1" mass=".1"/></body>
      <body name="right_thumb_DP" pos="0 0 .18"><geom size=".1"/></body>
      <body name="right_index_DP" pos=".18 0 0"><geom size=".1"/></body>
      <body name="right_middle_DP" pos="-.18 0 0"><geom size=".1"/></body>
      </worldbody></mujoco>''')
    d=mujoco.MjData(m);mujoco.mj_forward(m,d);before=d.qpos.copy()
    points,normals,forces,loads=contact_centroids(m,d)
    assert points.shape==(3,3) and np.all(loads>0)
    np.testing.assert_allclose(normals[0],[0,0,1],atol=1e-8)
    assert forces[0,2]<0
    assert np.all(np.sum(normals*forces,axis=1)<0)
    assert np.array_equal(before,d.qpos)
    assert not np.any(d.qfrc_applied) and not np.any(d.xfrc_applied)
