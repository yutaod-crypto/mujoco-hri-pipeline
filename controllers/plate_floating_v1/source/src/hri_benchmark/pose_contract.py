"""Measured pose semantics, independent of robot, task and joint presets.

These checks describe an endpoint. Collision clearance, actuator feasibility and
motion quality must still be admitted along the entire executed path.
"""
import numpy as np


def lowered_points(current, initial, *, maximum_heights, minimum_drop,
                   upward_axis=(0., 0., 1.), height_origin=(0., 0., 0.)):
    """Check named points really descend and finish below declared heights.

    Positions, origin and upward_axis use the same fixed coordinate frame.
    Names and dimensional bounds are supplied by the task/robot adapter. This
    does not assume a world Z axis, two arms, a tabletop, or a specific robot.
    """
    names = set(maximum_heights)
    if not names or not names <= current.keys() or not names <= initial.keys():
        raise ValueError('Every constrained point needs current and initial positions')
    axis = np.asarray(upward_axis, dtype=float)
    origin = np.asarray(height_origin, dtype=float)
    if (axis.shape != (3,) or origin.shape != (3,) or
            not np.isfinite(np.r_[axis, origin]).all() or np.linalg.norm(axis) < 1e-12):
        raise ValueError('A finite origin and nonzero upward axis are required')
    axis = axis / np.linalg.norm(axis)
    measurements = {}
    violations = []
    for name in sorted(names):
        now, before = np.asarray(current[name], float), np.asarray(initial[name], float)
        drop_limit = float(minimum_drop[name] if isinstance(minimum_drop, dict) else minimum_drop)
        ceiling = float(maximum_heights[name])
        if (now.shape != (3,) or before.shape != (3,) or
                not np.isfinite(np.r_[now, before, drop_limit, ceiling]).all() or drop_limit < 0):
            raise ValueError('Finite 3D positions and nonnegative drop bounds are required')
        height = float((now - origin) @ axis)
        drop = float((before - now) @ axis)
        measurements[name] = dict(height_m=height, drop_m=drop,
                                  position=now.tolist())
        if height > ceiling:
            violations.append(dict(point=name, reason='above_height_bound',
                                   measured_m=height, limit_m=ceiling))
        if drop < drop_limit:
            violations.append(dict(point=name, reason='insufficient_lowering',
                                   measured_m=drop, limit_m=drop_limit))
    return dict(passed=not violations, points=measurements, violations=violations)
