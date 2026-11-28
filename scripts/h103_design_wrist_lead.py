"""Propose a simpler H1-03 approach/pickup. This does not admit execution.

Keep the existing object-relative grasp; choose a lower pregrasp and compatible
arm configurations, coordinate the selected joint roles, then track the grasp frame continuously.
The generated suffix must stop at left_carry entry: its later joins are NOT repaired.
"""
import argparse
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from hri_benchmark.arm_posture import ARM_JOINTS, elbow_geometry
from hri_benchmark.hand_control import SUFFIXES
from hri_benchmark.joint_roles import fit_pose_frame, try_wrist_roll, wrist_led_reach, transport_reach, sampled_speed_duration


def build(source, output, timing='early_roll'):
    source, output = Path(source), Path(output)
    output.mkdir(parents=True, exist_ok=False)
    names = ('scene.xml', 'scene.json', 'turn_plan.json', 'left_grasp_fit.json')
    inputs = {name: hashlib.sha256((source/name).read_bytes()).hexdigest() for name in names}
    plan = deepcopy(json.loads((source/'turn_plan.json').read_text()))
    spec = json.loads((source/'scene.json').read_text())
    model = mujoco.MjModel.from_xml_path(str(source/'scene.xml'))
    data = mujoco.MjData(model)  # Scratch FK only; never a physical reset.
    for name, value in spec.get('robot_reset_joints_rad', {}).items():
        data.qpos[model.joint(name).qposadr[0]] = value
    for side, values in plan['reset_arm'].items():
        for name, value in zip(ARM_JOINTS, values):
            data.qpos[model.joint(f'{side}_{name}_joint').qposadr[0]] = value
    ids = [model.joint('left_'+name+'_joint').id for name in ARM_JOINTS]
    qa = model.jnt_qposadr[ids]
    palm = model.body('left_hand_C_MC').id
    bodies = [model.body('left_'+name+'_link').id for name in
              ('shoulder_yaw', 'elbow', 'wrist_pitch')]
    lo, hi = model.jnt_range[ids, 0]+.012, model.jnt_range[ids, 1]-.012
    lo[1] = max(.03, lo[1])
    lo[5:] = np.maximum(lo[5:], -np.radians(70))
    hi[5:] = np.minimum(hi[5:], np.radians(70))
    hi[2] = min(hi[2], np.radians(125))
    reference = np.array(json.loads((source/'left_grasp_fit.json').read_text())['arm'])
    reference[2] = np.radians(110)

    def forward(q):
        data.qpos[qa] = q
        mujoco.mj_kinematics(model, data)
        return data.xpos[palm].copy(), data.xmat[palm].reshape(3, 3).copy()

    solves = []

    def solve(position, rotation, seed):
        q, evidence = fit_pose_frame(position, rotation, seed, reference, lo, hi,
                                    forward, active_indices=range(7))
        solves.append(evidence)
        if not evidence['kinematic_passed']:
            (output/'rejection.json').write_text(json.dumps(dict(
                reason='Cannot maintain grasp frame inside posture bounds',
                solves=solves, input_sha256=inputs, physical_admission=False), indent=2))
            raise ValueError('Unreachable grasp frame; redesign posture before physics')
        return q

    phase_names = ('left_ready', 'left_lower', 'left_insert', 'left_close', 'left_lift')
    rows = {name: [row for row in plan['path'] if row['phase'] == name] for name in phase_names}
    if any(len(values) < 2 for values in rows.values()):
        raise ValueError('This adapter requires the five H1-03 pickup phases')
    grasp, rotation = forward(np.array(rows['left_close'][0]['arms']['left']))
    start = np.array(plan['reset_arm']['left'])
    # First make the isolated-roll decision explicit. A complete grasp rotation
    # typically also specifies finger heading, so roll alone may not be sufficient.
    _, roll = try_wrist_roll(start, rotation, forward, lo, hi)
    qclose = solve(grasp, rotation, reference)
    pregrasp = grasp + [-.025, -.025, .035]
    qpre = solve(pregrasp, rotation, qclose)
    if timing not in ('early_roll', 'transport_then_align'):
        raise ValueError('Unknown joint-role timing')
    connect = wrist_led_reach if timing == 'early_roll' else transport_reach
    approach = connect(start, qpre, [r['u'] for r in rows['left_ready']])
    for row, q in zip(rows['left_ready'], approach):
        row['arms']['left'] = q.tolist()
    previous = qpre.copy()
    for phase, end in [('left_lower', grasp+[-.015, -.015, 0]), ('left_insert', grasp)]:
        begin = forward(previous)[0]
        for row in rows[phase]:
            previous = solve((1-row['u'])*begin+row['u']*end, rotation, previous)
            row['arms']['left'] = previous.tolist()
    for row in rows['left_close']:
        row['arms']['left'] = previous.tolist()
    for row in rows['left_lift']:
        u = row['u']
        previous = solve(grasp+[0, 0, .12*u], rotation, previous)
        row['arms']['left'] = previous.tolist()
        row['object_position'] = (np.array(plan['base_plan']['initial_object'])+[0, 0, .12*u]).tolist()
        row['bearings']['left'] = 45.

    reports = []
    for phase in plan['phases']:
        name = phase['name']
        if name not in rows:
            continue
        samples = rows[name]
        q = np.array([r['arms']['left'] for r in samples])
        # Preserve the first experimental timing for reproducible comparison.
        # The report also exposes both-arm estimates rather than silently claiming
        # the selected-arm estimate is a whole-body rate certificate.
        minimum = phase['duration'] if name == 'left_close' else .6
        duration = sampled_speed_duration(q, [r['u'] for r in samples], .75,
                                         quintic=name == 'left_ready', minimum_duration_s=minimum)
        phase['duration'] = round(duration, 3)
        whole = np.array([r['arms']['left']+r['arms']['right'] for r in samples])
        both_duration = sampled_speed_duration(whole, [r['u'] for r in samples], 1.2,
                                               quintic=name == 'left_ready', minimum_duration_s=minimum)
        features = []
        for value in q:
            p, r = forward(value)
            s, e, w = data.xpos[bodies]
            features.append(dict(palm=p, bend=np.degrees(elbow_geometry(s, e, w)['bend_rad']),
                                 elevation=np.degrees(np.arccos(np.clip(-(e-s)[2]/np.linalg.norm(e-s), -1, 1)))))
        reports.append(dict(phase=name, duration_s=phase['duration'],
                            both_arm_1_2_rad_s_estimated_duration_s=both_duration,
                            joint_travel_deg=np.degrees(abs(np.diff(q, axis=0)).sum(axis=0)).tolist(),
                            minimum_elbow_bend_deg=min(f['bend'] for f in features),
                            maximum_elevation_deg=max(f['elevation'] for f in features),
                            palm_path_m=float(np.linalg.norm(np.diff([f['palm'] for f in features], axis=0), axis=1).sum())))
    # Metadata does not grant execution. Downstream screen must bind this exact
    # plan and enforce its local stop, including human occupancy and finger limits.
    output.joinpath('candidate_turn_plan.json').write_text(json.dumps(plan, indent=2))
    report = dict(method='selected posture + explicit joint roles + continuous grasp-frame IK',
                  orientation_timing=timing,
                  allowed_stop_phase='left_carry', later_joins_repaired=False,
                  full_task_success=False, human_review='pending', physical_admission=False,
                  isolated_roll_decision=roll,
                  joint_role_reason='Grasp position changes and the complete palm frame cannot be obtained by a stationary roll alone',
                  pregrasp_offset_m=[-.025, -.025, .035], phases=reports,
                  maximum_position_error_m=max(r['position_error_m'] for r in solves),
                  maximum_orientation_error_rad=max(r['orientation_error_rad'] for r in solves),
                  input_sha256=inputs,
                  candidate_sha256=hashlib.sha256((output/'candidate_turn_plan.json').read_bytes()).hexdigest())
    output.joinpath('proposal_report.json').write_text(json.dumps(report, indent=2))
    if timing == 'transport_then_align':
        # Export the same free pregrasp reach through the task-independent API.
        # The static fixture check is deliberately narrower than the study's
        # moving-human/whole-robot physical admission.
        scene_joints = dict(spec.get('robot_reset_joints_rad', {}))
        for side, values in plan['reset_arm'].items():
            scene_joints.update({side+'_'+n+'_joint': v for n, v in zip(ARM_JOINTS, values)})
        reach = rows['left_ready']
        bodies = []
        root = model.body('left_shoulder_pitch_link').id
        for body in range(1, model.nbody):
            parent = body
            while parent and parent != root:
                parent = model.body_parentid[parent]
            if parent == root:
                bodies.append(model.body(body).name)
        request = dict(schema='hri-arm-request-v1', model=os.path.relpath(source/'scene.xml', output),
                       intent='reach', scene_joints_rad=scene_joints,
                       arm=dict(joints={n: 'left_'+n+'_joint' for n in ARM_JOINTS},
                                frames=dict(palm='left_hand_C_MC', shoulder='left_shoulder_yaw_link',
                                            elbow='left_elbow_link', wrist='left_wrist_pitch_link', torso='torso_link'),
                                outward_axis_torso=[0, 1, 0]),
                       start_joints_rad=start.tolist(), goal=dict(joints_rad=qpre.tolist()),
                       reference_provenance=dict(kind='engineering_posture', source='h103_design_reach',
                                                 human_motion_fitted=False, grasp_preserved=True),
                       posture_limits=dict(minimum_elbow_bend_deg=20, maximum_elevation_deg=90, maximum_wrist_bend_deg=70),
                       finger_preshape={'left_'+name: [reach[0]['hands']['left'][i], reach[-1]['hands']['left'][i]]
                                        for i, name in enumerate(SUFFIXES)},
                       collision_screen=dict(moving_bodies=bodies,
                                             obstacle_geoms=[model.geom(g).name for g in range(model.ngeom)
                                                             if (model.geom(g).name.startswith('fixture_') or model.geom(g).name == 'floor')
                                                             and (model.geom_contype[g] or model.geom_conaffinity[g])]),
                       maximum_joint_speed_rad_s=.75, samples=len(reach))
        output.joinpath('arm_request.json').write_text(json.dumps(request, indent=2))
    print(json.dumps(report, indent=2))
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--timing', choices=('early_roll', 'transport_then_align'), default='early_roll',
                        help='early_roll reproduces the first diagnostic; transport_then_align prioritizes shoulder/elbow transport')
    args = parser.parse_args()
    build(args.source, args.output, args.timing)
