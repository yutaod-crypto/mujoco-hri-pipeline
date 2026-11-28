"""Measured rigid-object grasp frames for any number of end effectors.

This geometry does not establish grip stability. The task controller must retain
contact/load gates and solve its own robot IK and collision constraints.
"""
import numpy as np


def _pose(position, rotation):
    p, r = np.asarray(position, float), np.asarray(rotation, float)
    if (p.shape != (3,) or r.shape != (3, 3) or
            not np.isfinite(p).all() or not np.isfinite(r).all() or
            not np.allclose(r.T @ r, np.eye(3), atol=1e-6, rtol=0) or
            not np.isclose(np.linalg.det(r), 1., atol=1e-6, rtol=0)):
        raise ValueError('Finite position and proper rotation matrix required')
    return p, r


def relative_grasp_frames(object_position, object_rotation, effector_poses):
    """Capture actual effector poses relative to the measured object frame.

    effector_poses maps adapter-defined names to (world position, world rotation).
    Call again after grip geometry changes; do not reuse stale nominal offsets.
    """
    p, r = _pose(object_position, object_rotation)
    if not effector_poses:
        raise ValueError('At least one measured end effector required')
    result = {}
    for name, pose in effector_poses.items():
        ep, er = _pose(*pose)
        result[name] = dict(offset=r.T @ (ep-p), rotation=r.T @ er)
    return result


def effector_targets(object_position, object_rotation, grasp_frames):
    """Compose hand/tool targets for an object goal; no simulator state writes."""
    p, r = _pose(object_position, object_rotation)
    if not grasp_frames:
        raise ValueError('At least one measured grasp frame required')
    result = {}
    for name, frame in grasp_frames.items():
        offset, rotation = _pose(frame['offset'], frame['rotation'])
        result[name] = (p+r @ offset, r @ rotation)
    return result


def measured_grasp_frames(model, data, object_body, effector_bodies):
    """Read already-forwarded MuJoCo body poses without mutating live state."""
    obj = model.body(object_body).id
    poses = {name: (data.xpos[model.body(body).id].copy(),
                   data.xmat[model.body(body).id].reshape(3, 3).copy())
             for name, body in effector_bodies.items()}
    return relative_grasp_frames(data.xpos[obj], data.xmat[obj].reshape(3, 3), poses)
