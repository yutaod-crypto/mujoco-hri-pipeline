import json
import numpy as np
from scipy.spatial.transform import Rotation
from hri_benchmark.scene import ROOT
import sys
sys.path.insert(0, str(ROOT/'scripts'))
from receiving_hand import ReceivingHand


def test_waiting_distance_preserves_the_final_fork_goal():
    spec = json.loads((ROOT/'configs/fork_palmdown_receiver.json').read_text())
    waiting = ReceivingHand(spec)
    direct_spec = dict(spec, ready_wrist_offset_local=[0., 0., 0.])
    direct = ReceivingHand(direct_spec)
    np.testing.assert_allclose(waiting.fork_position, direct.fork_position, atol=1e-10)
    p, _ = waiting.pose(5.)
    p0, _ = direct.pose(5.)
    axis = Rotation.from_quat(spec['fork_quaternion'], scalar_first=True).apply([1.,0.,0.])
    assert np.dot(p['wrist.L'] - p0['wrist.L'], axis) > .06


def test_unused_fingers_can_clear_the_robot_without_changing_the_grasp_fingers():
    spec = json.loads((ROOT/'configs/fork_palmdown_receiver.json').read_text())
    curled = ReceivingHand(spec)
    relaxed_spec = dict(spec, other_finger_flexion={})
    relaxed = ReceivingHand(relaxed_spec)
    p, _ = curled.pose(5.)
    p0, _ = relaxed.pose(5.)
    for finger in (1, 2):
        np.testing.assert_allclose(p[f'finger{finger}-3.L'], p0[f'finger{finger}-3.L'], atol=1e-10)
    assert np.linalg.norm(p['finger4-3.L'] - p0['finger4-3.L']) > .02
