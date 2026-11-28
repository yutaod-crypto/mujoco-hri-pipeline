"""Engineering posture preferences for G1; no learned human-motion prior."""
import numpy as np
from scipy.spatial.transform import Rotation as R

ARM_JOINTS = ('shoulder_pitch', 'shoulder_roll', 'shoulder_yaw', 'elbow',
              'wrist_roll', 'wrist_pitch', 'wrist_yaw')


def fitted_grasp_reference(fit):
    """Normalize a fitted physical hand into plate coordinates, without mirroring."""
    z = R.from_euler('z', fit['bearing'], degrees=True).as_matrix()
    return dict(palm_offset_m=(z.T @ (np.asarray(fit['palm'])-fit['origin'])).tolist(),
                palm_rotation=(z.T @ R.from_quat(fit['quaternion_wxyz'], scalar_first=True).as_matrix()).tolist(),
                normals=(np.asarray(fit['normals']) @ z).tolist())


def grasp_pose(reference, object_position, bearing_deg, extra=(0., 0., 0.)):
    z = R.from_euler('z', bearing_deg, degrees=True).as_matrix()
    return (np.asarray(object_position)+z @ reference['palm_offset_m']+extra,
            z @ reference['palm_rotation'])


def elbow_geometry(shoulder, elbow, wrist):
    """Geometric bend and swivel direction; encoder zero is not anatomical zero.

    Swivel direction is undefined when the elbow lies on the shoulder-wrist line.
    This geometric proxy is not a biomechanical calibration of the robot.
    """
    s, e, w = (np.asarray(x, float) for x in (shoulder, elbow, wrist))
    upper, lower, axis = e-s, w-e, w-s
    lengths = np.array([np.linalg.norm(x) for x in (upper, lower, axis)])
    if not np.isfinite(lengths).all() or np.min(lengths) < 1e-9:
        raise ValueError('Degenerate or non-finite arm geometry')
    bend = np.arccos(np.clip(upper @ lower/(lengths[0]*lengths[1]), -1., 1.))
    axis /= lengths[2]
    offset = upper-axis*(upper @ axis)
    radius = np.linalg.norm(offset)
    return dict(bend_rad=float(bend), swivel_radius_m=float(radius),
                swivel_direction=None if radius < 1e-7 else (offset/radius).tolist())


def wrist_bounds(low, high, maximum_deg=45.):
    low, high = np.array(low, float, copy=True), np.array(high, float, copy=True)
    if not 0 < maximum_deg < 90:
        raise ValueError('Local wrist-bend bound must be between 0 and 90 degrees')
    low[5:7] = np.maximum(low[5:7], -np.radians(maximum_deg))
    high[5:7] = np.minimum(high[5:7], np.radians(maximum_deg))
    if np.any(low >= high):
        raise ValueError('No feasible wrist-bend interval')
    return low, high


def posture_residual(q, reference, preferred_deg=30.):
    """Continuity plus soft bend preference; axial forearm roll is separate."""
    q, reference = np.asarray(q), np.asarray(reference)
    return np.r_[.0004*(q-reference),
                 .01*np.maximum(abs(q[5:7])-np.radians(preferred_deg), 0.)]
