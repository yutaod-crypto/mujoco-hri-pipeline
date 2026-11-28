import mujoco
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from hri_benchmark.object_frames import (
    relative_grasp_frames, effector_targets, measured_grasp_frames,
)


@pytest.mark.parametrize('effectors', [('gripper',), ('tool_a', 'tool_b', 'support')])
def test_goal_transport_preserves_each_measured_grasp(effectors):
    # Arbitrary object rotation and names: no plate, G1 or left/right assumptions.
    p = np.array([.2, -.5, .8]); r = Rotation.from_euler('xyz', [.3, -.7, .4]).as_matrix()
    poses = {name: (p + np.array([.1*i, -.2, .3]),
                    Rotation.from_euler('xyz', [.2*i, .5, -.3]).as_matrix())
             for i, name in enumerate(effectors)}
    frames = relative_grasp_frames(p, r, poses)
    goal_p = np.array([-.7, .6, 1.2]); goal_r = Rotation.from_euler('xyz', [-.4, .8, 1.1]).as_matrix()
    moved = effector_targets(goal_p, goal_r, frames)
    recovered = relative_grasp_frames(goal_p, goal_r, moved)
    for name in effectors:
        np.testing.assert_allclose(recovered[name]['offset'], frames[name]['offset'], atol=1e-14)
        np.testing.assert_allclose(recovered[name]['rotation'], frames[name]['rotation'], atol=1e-14)
        # Same object pose must reproduce the measured pose, not a nominal grasp.
        unchanged = effector_targets(p, r, frames)[name]
        np.testing.assert_allclose(unchanged[0], poses[name][0], atol=1e-14)
        np.testing.assert_allclose(unchanged[1], poses[name][1], atol=1e-14)


def test_changed_grip_requires_new_measurement_and_does_not_write_physics():
    m = mujoco.MjModel.from_xml_string('''<mujoco><worldbody>
      <body name="payload" pos=".2 .1 .8"><freejoint/><geom size=".05"/></body>
      <body name="gripper" pos=".4 .1 .9"><joint name="slide" type="slide" axis="1 0 0"/><geom size=".02"/></body>
      </worldbody></mujoco>''')
    d = mujoco.MjData(m); mujoco.mj_forward(m, d)
    old = measured_grasp_frames(m, d, 'payload', {'arm': 'gripper'})
    d.qpos[m.joint('slide').qposadr[0]] += .03; mujoco.mj_forward(m, d)
    before = d.qpos.copy(), d.qvel.copy(), d.ctrl.copy()
    new = measured_grasp_frames(m, d, 'payload', {'arm': 'gripper'})
    np.testing.assert_allclose(new['arm']['offset']-old['arm']['offset'], [.03, 0, 0], atol=1e-14)
    for actual, expected in zip((d.qpos, d.qvel, d.ctrl), before):
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize('bad_rotation', [np.diag([1., 1., -1.]), np.zeros((3, 3)), np.full((3, 3), np.nan)])
def test_invalid_object_frames_are_rejected(bad_rotation):
    with pytest.raises(ValueError, match='proper rotation'):
        relative_grasp_frames([0, 0, 0], bad_rotation, {'arm': ([0, 0, 0], np.eye(3))})
