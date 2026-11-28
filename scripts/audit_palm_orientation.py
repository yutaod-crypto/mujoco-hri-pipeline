"""Measure palm facing independently of hand travel in a frozen fork recording.

This is a pose diagnostic, not a human-naturalness or physical-success evaluator.
The episode is read-only; write derived evidence with --output outside the episode.
"""
import argparse
import hashlib
import json
from pathlib import Path

import h5py
import mujoco
import numpy as np


def unit(v):
    length = np.linalg.norm(v)
    if length < 1e-9:
        raise ValueError('Degenerate palm-frame landmarks')
    return v / length


def angle_from_down(normal):
    return float(np.degrees(np.arccos(np.clip(-normal[2], -1., 1.))))


def audit(episode):
    episode = Path(episode).resolve()
    model = mujoco.MjModel.from_xml_path(str(episode / 'scene.xml'))
    data = mujoco.MjData(model)
    robot = model.body('right_hand_C_MC').id
    human = model.body('human_wrist.L').id
    # These MakeHuman bone bodies are world children in the unposed source mesh.
    names = ['human_wrist.L', 'human_finger3-1.L', 'human_finger2-1.L', 'human_finger5-1.L']
    if any(model.body_parentid[model.body(n).id] != 0 for n in names):
        raise ValueError('Expected the source MakeHuman mocap bone layout')
    wrist, middle, index, little = [model.body_pos[model.body(n).id].copy() for n in names]
    longitudinal = unit(middle - wrist)
    transverse = unit(index - little - longitudinal * np.dot(index - little, longitudinal))
    human_normal = unit(np.cross(longitudinal, transverse))
    # Positive MCP flexion identifies the W01 palmar side, rather than guessing
    # that the wrist's longitudinal +Z axis is the palm normal.
    joint = model.joint('right_index_MCP_FE').qposadr[0]
    data.qpos[joint] = 0.
    mujoco.mj_kinematics(model, data)
    distal = model.body('right_index_DP').id
    start = data.xpos[distal].copy()
    palm_rotation = data.xmat[robot].reshape(3, 3).copy()
    data.qpos[joint] = 1e-4
    mujoco.mj_kinematics(model, data)
    flex_direction = unit(palm_rotation.T @ (data.xpos[distal] - start))
    if flex_direction[0] < .99:
        raise ValueError('W01 palmar +X calibration does not match this model')
    robot_normal = np.array([1., 0., 0.])
    measurements = json.loads((episode / 'measurements.json').read_text())
    samples = []
    with h5py.File(episode / 'trajectory.h5') as trajectory:
        if len(trajectory['time']) != len(measurements):
            raise ValueError('Measurement/state lengths differ')
        for i, measurement in enumerate(measurements):
            for field in ('qpos', 'mocap_pos', 'mocap_quat'):
                getattr(data, field)[:] = trajectory[field][i]
            mujoco.mj_kinematics(model, data)
            rn = data.xmat[robot].reshape(3, 3) @ robot_normal
            hn = data.xmat[human].reshape(3, 3) @ human_normal
            samples.append(dict(state_index=i, time_s=float(trajectory['time'][i]),
                                phase=measurement['phase'], robot_normal_world=rn.tolist(),
                                human_normal_world=hn.tolist(),
                                robot_angle_from_down_deg=angle_from_down(rn),
                                human_angle_from_down_deg=angle_from_down(hn)))
    phases = {}
    for phase in dict.fromkeys(s['phase'] for s in samples):
        rows = [s for s in samples if s['phase'] == phase]
        phases[phase] = dict(start_s=rows[0]['time_s'], end_s=rows[-1]['time_s'])
        for actor in ('robot', 'human'):
            values = [s[actor + '_angle_from_down_deg'] for s in rows]
            phases[phase][actor] = dict(min_deg=min(values), max_deg=max(values), mean_deg=float(np.mean(values)))
    return dict(schema_version=1, episode=episode.name,
                interpretation='0 deg palm down; 90 deg sideways; 180 deg palm up. World-facing angle, not anatomical forearm pronation.',
                naturalness_validated=False, physical_success_reassessed=False,
                local_normals=dict(robot=robot_normal.tolist(), human=human_normal.tolist()),
                calibration=dict(robot_positive_index_flexion_direction=flex_direction.tolist(),
                                 human='Cross of wrist-to-middle MCP and little-to-index MCP, orthonormalized; palmar side follows source finger-flexion convention.'),
                artifact_sha256={name: hashlib.sha256((episode / name).read_bytes()).hexdigest()
                                 for name in ('scene.xml', 'trajectory.h5', 'measurements.json')},
                script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                phases=phases, samples=samples)


def design_checks(evidence, full=True):
    """Local design limits, not a claim of human comfort or naturalness."""
    phases = evidence.get('phases', {})
    checks = {}
    for phase in ('approach', 'close', 'lift', 'hold'):
        value = phases.get(phase, {}).get('robot', {}).get('max_deg')
        checks['robot_' + phase + '_palm_down'] = isinstance(value, (int, float)) and 0 <= value <= 15.
    if full:
        for phase in ('human_retention', 'retreat'):
            value = phases.get(phase, {}).get('human', {}).get('max_deg')
            checks['human_' + phase + '_overhand'] = isinstance(value, (int, float)) and 0 <= value <= 45.
    return dict(passed=all(checks.values()), checks=checks,
                robot_limit_deg=15., human_limit_deg=45. if full else None,
                limits='Local engineering criteria; world-facing palm angles, not anatomical comfort limits.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('episode', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--check-design', choices=['pickup', 'full'])
    args = parser.parse_args()
    result = audit(args.episode)
    if args.check_design:
        result['design_checks'] = design_checks(result, args.check_design == 'full')
    if args.output:
        if args.output.resolve().is_relative_to(args.episode.resolve()):
            parser.error('Store derived orientation evidence outside the frozen episode')
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k: v for k, v in result.items() if k != 'samples'}, indent=2))

    if args.check_design and not result['design_checks']['passed']:
        raise SystemExit(2)
