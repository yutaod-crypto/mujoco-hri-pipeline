import numpy as np
import pytest
from hri_benchmark.motion_quality import path_shape, detour_flag


def test_direct_reach_and_side_swing_have_same_endpoints_but_different_flags():
    u=np.linspace(0,1,101)
    direct=np.c_[.17*u,np.zeros_like(u),np.zeros_like(u)]
    swing=direct.copy();swing[:,1]=.25*np.sin(np.pi*u)
    assert not detour_flag(path_shape(direct))
    assert detour_flag(path_shape(swing))
    assert path_shape(swing)['maximum_distance_from_segment_m']==pytest.approx(.25)
    assert np.allclose(direct[[0,-1]],swing[[0,-1]])


def test_path_diagnostic_is_invariant_to_rigid_frame_changes():
    p=np.array([[0,0,0],[.1,.25,0],[.2,0,0]])
    r=np.array([[0,-1,0],[1,0,0],[0,0,1]])
    assert path_shape(p@r.T+[2,-4,1])==pytest.approx(path_shape(p))


def test_closed_excursion_is_flagged_but_rest_is_not():
    assert detour_flag(path_shape([[0,0,0],[.2,0,0],[0,0,0]]))
    assert not detour_flag(path_shape(np.zeros((20,3))))
    with pytest.raises(ValueError):path_shape([[np.nan,0,0],[0,0,0]])
