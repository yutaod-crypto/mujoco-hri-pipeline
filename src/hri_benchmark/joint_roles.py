"""Small, explicit planning primitives. These produce proposals, not admission.

Joint role order: shoulder pitch/roll/yaw, elbow, wrist roll/pitch/yaw. Axial
wrist roll is distinct from wrist bending. No function writes live simulator state.
"""
import numpy as np
from scipy.optimize import minimize_scalar, least_squares
from scipy.spatial.transform import Rotation


def smooth_fraction(value):
    u = np.clip(np.asarray(value, dtype=float), 0., 1.)
    return u**3 * (10. + u * (-15. + 6. * u))


def fit_pose_frame(position, rotation, seed, reference, lower, upper, forward,
                   *, active_indices, position_tolerance_m=.0005,
                   orientation_tolerance_rad=.003, max_evaluations=70,
                   posture_weights=None, continuity_weights=None):
    """Fit a task frame near an explicit posture, with inactive joints frozen.

    ``forward`` uses scratch FK. Failure returns evidence, never permission to
    relax the task frame, change the grasp or release additional joints.
    """
    seed, reference, lo, hi = (np.asarray(x, float) for x in (seed, reference, lower, upper))
    position, rotation = np.asarray(position, float), np.asarray(rotation, float)
    raw_active = np.asarray(active_indices)
    if (not np.issubdtype(raw_active.dtype, np.integer) or
            not np.isfinite([position_tolerance_m, orientation_tolerance_rad]).all() or
            min(position_tolerance_m, orientation_tolerance_rad) <= 0 or
            not isinstance(max_evaluations, int) or max_evaluations < 1):
        raise ValueError('Integer joint indices, positive tolerances and solve budget required')
    active = raw_active.astype(int)
    if (seed.ndim != 1 or any(x.shape != seed.shape for x in (reference, lo, hi)) or
            not np.isfinite(np.r_[seed, reference, lo, hi]).all() or np.any(lo >= hi) or
            active.ndim != 1 or not len(active) or len(set(active.tolist())) != len(active) or
            np.any(active < 0) or np.any(active >= len(seed)) or position.shape != (3,) or
            rotation.shape != (3, 3) or not np.isfinite(position).all() or
            not np.isfinite(rotation).all() or not np.allclose(rotation.T@rotation, np.eye(3), atol=1e-7) or
            not np.isclose(np.linalg.det(rotation), 1., atol=1e-7)):
        raise ValueError('Invalid finite pose, posture, bounds or active joint group')
    inactive = np.setdiff1d(np.arange(len(seed)), active)
    weights = []
    for values in (posture_weights, continuity_weights):
        values = np.ones_like(seed) if values is None else np.asarray(values, float)
        if values.shape != seed.shape or not np.isfinite(values).all() or np.any(values < 0):
            raise ValueError('Finite nonnegative joint-role weights required')
        weights.append(values)
    if np.any(seed[inactive] < lo[inactive]) or np.any(seed[inactive] > hi[inactive]):
        raise ValueError('Frozen joint outside bounds')
    def expand(values):
        q = seed.copy(); q[active] = values
        return q
    def residual(values):
        q = expand(values); p, r = forward(q)
        return np.r_[20*(p-position), 4*Rotation.from_matrix(rotation@r.T).as_rotvec(),
                     .012*(q-reference)*weights[0], .01*(q-seed)*weights[1]]
    fit = least_squares(residual, np.clip(seed[active], lo[active]+1e-8, hi[active]-1e-8),
                        bounds=(lo[active], hi[active]), max_nfev=max_evaluations,
                        gtol=1e-9, ftol=1e-9, xtol=1e-9)
    q = expand(fit.x); p, r = forward(q)
    error = float(np.linalg.norm(p-position))
    angle = float(Rotation.from_matrix(rotation@r.T).magnitude())
    passed = bool(np.isfinite(q).all() and error <= position_tolerance_m and angle <= orientation_tolerance_rad)
    return q, dict(kinematic_passed=passed, position_error_m=error,
                   orientation_error_rad=angle, evaluations=fit.nfev,
                   solver_converged=bool(fit.success), active_joint_indices=active.tolist(),
                   frozen_joint_indices=inactive.tolist(), physical_admission=False)


def try_wrist_roll(start, target_rotation, forward, lower, upper, *,
                   roll_index=4, position_tolerance_m=.002,
                   orientation_tolerance_rad=.02, samples=81):
    """Try ONLY axial roll; return an explicit rejection before recruiting joints.

    ``forward(q)`` must use scratch state and return (palm position, rotation).
    All other joints are fixed exactly. Check the complete orientation, not just
    the palm normal. Report palm drift throughout the roll (bent wrists can move
    the palm). Collision admission is a separate mandatory step for either result.
    """
    q = np.asarray(start, float).copy()
    lo, hi = np.asarray(lower, float), np.asarray(upper, float)
    target = np.asarray(target_rotation, float)
    if (q.ndim != 1 or lo.shape != q.shape or hi.shape != q.shape or
            not np.isfinite(np.r_[q, lo, hi]).all() or np.any(lo >= hi) or
            np.any(q < lo) or np.any(q > hi) or not 0 <= roll_index < len(q)):
        raise ValueError('Finite starting joints inside valid bounds required')
    if (target.shape != (3, 3) or not np.isfinite(target).all() or
            not np.allclose(target.T @ target, np.eye(3), atol=1e-7) or
            not np.isclose(np.linalg.det(target), 1., atol=1e-7)):
        raise ValueError('Target must be a rotation matrix')
    if (not isinstance(samples, int) or samples < 3 or
            not np.isfinite([position_tolerance_m, orientation_tolerance_rad]).all() or
            min(position_tolerance_m, orientation_tolerance_rad) <= 0):
        raise ValueError('Positive tolerances and at least three samples required')
    origin, _ = forward(q.copy())

    def angle(value):
        candidate = q.copy()
        candidate[roll_index] = value
        _, rotation = forward(candidate)
        error = Rotation.from_matrix(target @ rotation.T).magnitude()
        if not np.isfinite(error):
            raise ValueError('Nonfinite forward kinematics')
        return float(error)

    # Search the actual bounded interval. Never wrap a limited joint across ±pi.
    grid = np.linspace(lo[roll_index], hi[roll_index], samples)
    errors = np.array([angle(value) for value in grid])
    i = int(np.argmin(errors))
    fit = minimize_scalar(angle, bounds=(grid[max(0, i-1)],
                                        grid[min(samples-1, i+1)]), method='bounded',
                          options={'xatol': 1e-10, 'maxiter': 100})
    candidates = [float(q[roll_index]), float(grid[i]), float(fit.x)]
    goal = min(candidates, key=lambda value: (angle(value), abs(value-q[roll_index])))
    path = np.tile(q, (samples, 1))
    path[:, roll_index] = np.linspace(q[roll_index], goal, samples)
    drift = max(float(np.linalg.norm(np.asarray(forward(row.copy())[0])-origin))
                for row in path)
    error = angle(goal)
    if not np.isfinite(drift):
        raise ValueError('Nonfinite palm position')
    passed = error <= orientation_tolerance_rad and drift <= position_tolerance_m
    return path, dict(kinematic_passed=bool(passed), active_joint_indices=[roll_index],
                      orientation_error_rad=error, maximum_palm_drift_m=drift,
                      roll_travel_rad=abs(goal-q[roll_index]),
                      reason=('roll_alone_satisfies_frame' if passed else
                              'roll_alone_cannot_satisfy_frame_and_position'),
                      physical_admission=False, human_naturalness_acceptance=False)


def wrist_led_reach(start, goal, progress, *, roll_index=4, roll_fraction=.45):
    """Connect selected postures monotonically, with roll completed early.

    This is a coordinated reach, not a palm-only flip. Other joints interpolate
    directly with no extra waypoint or reversal. It does not guarantee a straight
    Cartesian hand path: choose compatible endpoints and screen the swept arm.
    ``progress`` is the controller's path parameter; retime its actual time law.
    """
    start, goal, u = (np.asarray(x, float) for x in (start, goal, progress))
    if (start.ndim != 1 or goal.shape != start.shape or u.ndim != 1 or
            len(u) < 2 or not np.isfinite(np.r_[start, goal, u, roll_fraction]).all() or
            u[0] != 0 or u[-1] != 1 or np.any(np.diff(u) <= 0) or
            not 0 < roll_fraction <= 1 or not 0 <= roll_index < len(start)):
        raise ValueError('Finite endpoints and strictly increasing progress 0..1 required')
    path = start + u[:, None] * (goal-start)
    path[:, roll_index] = start[roll_index] + smooth_fraction(u/roll_fraction) * (
        goal[roll_index]-start[roll_index])
    path[[0, -1]] = [start, goal]
    return path


def sampled_speed_duration(path, progress, speed_rad_s, *, quintic=False,
                           minimum_duration_s=.6, samples=4001):
    """Estimate duration using the executed piecewise-linear path/time law.

    Include both arms in ``path``. This sampled planning estimate is not a
    continuous speed certificate; actual physics rates must pass separately.
    """
    q, u = np.asarray(path, float), np.asarray(progress, float)
    if (q.ndim != 2 or u.shape != (len(q),) or len(q) < 2 or
            not np.isfinite(q).all() or not np.isfinite(u).all() or
            u[0] != 0 or u[-1] != 1 or np.any(np.diff(u) <= 0) or
            not np.isfinite([speed_rad_s, minimum_duration_s]).all() or
            speed_rad_s <= 0 or minimum_duration_s <= 0 or samples < 3):
        raise ValueError('Invalid finite path, progress or rate bound')
    t = np.linspace(0., 1., samples)
    parameter = smooth_fraction(t) if quintic else t
    values = np.array([np.interp(parameter, u, q[:, j]) for j in range(q.shape[1])]).T
    peak = float(np.max(np.abs(np.diff(values, axis=0))) * (samples-1))
    return max(minimum_duration_s, peak/speed_rad_s)


def transport_reach(start, goal, progress, *, alignment_start=.2):
    """Shoulder/elbow transport with overlapping wrist alignment near approach.

    Endpoints must already specify a comfortable bent-elbow configuration. This
    is a small engineering reference, not a measured human synergy. It cannot
    repair an awkward chosen elbow route. Screen the entire arm and fingers.
    """
    q = wrist_led_reach(start, goal, progress, roll_fraction=1.)
    if q.shape[1] != 7 or not np.isfinite(alignment_start) or not 0 <= alignment_start < 1:
        raise ValueError('Seven arm joints and alignment start in [0, 1) required')
    start, goal, u = (np.asarray(x, float) for x in (start, goal, progress))
    # Preserve flexion while the shoulder raises/transports the forearm, then
    # extend toward the selected pregrasp. This task prior is not mocap-derived.
    q[:, 3] = start[3] + u*u*(goal[3]-start[3])
    alignment = smooth_fraction((u-alignment_start)/(1-alignment_start))
    q[:, 4:7] = start[4:7]+alignment[:, None]*(goal[4:7]-start[4:7])
    q[[0, -1]] = [start, goal]
    return q


def transport_retreat(start, goal, progress, *, alignment_start=.2):
    """Reverse the selected free reach: retract the elbow earlier while lowering.

    Requires an empty hand and a screened nearby rest pose. Never use this
    shortcut to reverse a grasp/contact trajectory or to carry a loaded object.
    """
    u = np.asarray(progress, float)
    return transport_reach(goal, start, 1-u[::-1], alignment_start=alignment_start)[::-1].copy()
