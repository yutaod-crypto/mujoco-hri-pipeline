import numpy as np
import pytest
from scipy.spatial.transform import Rotation as R
from hri_benchmark.joint_roles import try_wrist_roll, wrist_led_reach, transport_reach, sampled_speed_duration


def forward(q):
    return np.zeros(3), R.from_euler('x', q[4]).as_matrix()


def test_roll_flip_holds_upper_arm_and_respects_actual_joint_interval():
    q = np.array([.3, .2, .5, .7, -np.pi/2, 0, 0])
    original = q.copy()
    path, report = try_wrist_roll(q, R.from_euler('x', np.pi/2).as_matrix(),
                                  forward, np.full(7, -1.97), np.full(7, 1.97))
    assert report['kinematic_passed']
    assert np.all(path[:, [0, 1, 2, 3, 5, 6]] == q[[0, 1, 2, 3, 5, 6]])
    assert np.array_equal(q, original)
    assert report['roll_travel_rad'] == pytest.approx(np.pi, abs=1e-7)
    assert not report['physical_admission']


def test_unreachable_rotation_cannot_recruit_shoulder_silently():
    q = np.zeros(7)
    path, report = try_wrist_roll(q, R.from_euler('y', 1.).as_matrix(), forward,
                                  np.full(7, -1.97), np.full(7, 1.97))
    assert not report['kinematic_passed']
    assert np.all(path[:, :4] == 0)


def test_bent_wrist_palm_drift_rejects_otherwise_reachable_rotation():
    def bent(q):
        rotation = R.from_euler('x', q[4]).as_matrix()
        return rotation @ np.array([0, .06, 0]), rotation
    _, report = try_wrist_roll(np.zeros(7), R.from_euler('x', 1.).as_matrix(),
                               bent, np.full(7, -1.97), np.full(7, 1.97))
    assert report['orientation_error_rad'] < 1e-6
    assert report['maximum_palm_drift_m'] > .05
    assert not report['kinematic_passed']


def test_limited_joint_cannot_wrap_to_fake_a_flip():
    _, report = try_wrist_roll(np.zeros(7), R.from_euler('x', np.pi).as_matrix(),
                               forward, np.full(7, -1.97), np.full(7, 1.97))
    assert not report['kinematic_passed']
    assert report['roll_travel_rad'] <= 1.97


def test_coordinated_reach_has_no_joint_reversals_and_times_both_arms():
    start = np.zeros(7)
    goal = np.array([-.8, .1, 1.5, .5, -.4, .7, .4])
    u = np.linspace(0, 1, 61)
    q = wrist_led_reach(start, goal, u)
    assert np.allclose(np.abs(np.diff(q, axis=0)).sum(axis=0), np.abs(goal-start))
    assert np.allclose(q[27:, 4], goal[4])
    both = np.c_[q, 3*u]
    assert sampled_speed_duration(both, u, .75, quintic=True) == pytest.approx(7.5, rel=1e-4)


@pytest.mark.parametrize('target', [np.full((3, 3), np.nan), -np.eye(3)])
def test_invalid_frame_is_rejected(target):
    with pytest.raises(ValueError, match='rotation matrix'):
        try_wrist_roll(np.zeros(7), target, forward, np.full(7, -2), np.full(7, 2))


def test_transport_moves_shoulder_elbow_before_wrist_without_joint_reversals():
    start = np.zeros(7)
    goal = np.array([-.8, -.2, 1.5, .7, -.4, .7, .4])
    q = transport_reach(start, goal, np.linspace(0, 1, 61))
    assert np.all(q[:13, 4:] == 0)
    assert np.all(q[10, :4] != 0)
    assert q[10, 3] < goal[3]*(10/60)
    assert np.all(q[20, 4:] != 0)
    assert np.array_equal(q[-1], goal)
    assert np.allclose(abs(np.diff(q, axis=0)).sum(axis=0), abs(goal))
