"""Geometric path diagnostics; engineering flags, not human-motion acceptance."""
import numpy as np


def path_shape(points):
    p = np.asarray(points, dtype=float)
    if p.ndim != 2 or p.shape[1] != 3 or len(p) < 2 or not np.isfinite(p).all():
        raise ValueError('At least two finite XYZ samples are required')
    delta = p[-1] - p[0]
    chord = float(np.linalg.norm(delta))
    length = float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum())
    if chord > 1e-9:
        u = np.clip((p - p[0]) @ delta / chord**2, 0., 1.)
        distance = np.linalg.norm(p - (p[0] + u[:, None] * delta), axis=1)
    else:
        distance = np.linalg.norm(p - p[0], axis=1)
    return dict(length_m=length, chord_m=chord,
                length_to_chord=length/chord if chord > 1e-9 else None,
                excess_length_m=max(0., length-chord),
                maximum_distance_from_segment_m=float(distance.max()))


def detour_flag(shape, ratio=1.8, minimum_excess_m=.08):
    """Flag large excursions for review; clearance may justify a specific detour.

    Nearly coincident endpoints must not hide a loop behind an undefined ratio.
    Dense sampled execution or interpolation is required; endpoints alone cannot
    establish trajectory quality or collision clearance.
    """
    return (shape['excess_length_m'] > minimum_excess_m and
            (shape['length_to_chord'] is None or shape['length_to_chord'] > ratio))


def nominal_g1_paths(model, initial_data, plan):
    """Check sampled G1 palm paths in a private kinematic state before physics."""
    import mujoco
    from .arm_posture import ARM_JOINTS
    data=mujoco.MjData(model);data.qpos[:]=initial_data.qpos
    arms={s:[model.joint(s+'_'+n+'_joint').qposadr[0]for n in ARM_JOINTS]for s in ('left','right')}
    palms={s:model.body(s+'_hand_C_MC').id for s in arms}
    torso={a:model.joint('waist_'+a+'_joint').qposadr[0]for a in ('yaw','pitch','roll')}
    issues=[];rows=[]
    for phase in plan['phases']:
        samples=[r for r in plan['path']if r['phase']==phase['name']]
        if len(samples)<2:raise ValueError('Each phase requires a sampled path')
        points={s:[]for s in arms}
        for sample in samples:
            for side,qa in arms.items():data.qpos[qa]=sample['arms'][side]
            for axis,qa in torso.items():data.qpos[qa]=sample.get('waist_'+axis+'_rad',0.)
            mujoco.mj_kinematics(model,data)
            for side,palm in palms.items():points[side].append(data.xpos[palm].copy())
        for side in arms:
            shape=path_shape(points[side]);row=dict(side=side,phase=phase['name'],hand_path=shape);rows.append(row)
            if detour_flag(shape):issues.append(dict(side=side,phase=phase['name'],reason='large_hand_detour',**shape))
    return dict(passed=not issues,checks=dict(no_large_hand_detours=not issues),issues=issues,phases=rows,scope='Sampled nominal G1 hand-path quality; collision and physical checks remain required',human_review='pending')
