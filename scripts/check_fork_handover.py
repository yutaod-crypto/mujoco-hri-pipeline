"""Recompute transfer evidence from recorded contacts, independent of policy flags."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

import h5py
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation


def audit(episode):
    out = Path(episode)
    model = mujoco.MjModel.from_xml_path(str(out / 'scene.xml'))
    fork_id = model.body('fork').id
    config = json.loads((out/'execution.json').read_text())
    receiver = config.get('receiver', {})
    planning = config.get('planning')
    goal_samples = []; initial_goal_error = None
    if planning:
        goal_rotation = Rotation.from_quat(receiver['fork_quaternion'],scalar_first=True)
        goal_position = np.asarray(receiver['wrist_goal']) + goal_rotation.apply(np.asarray(receiver['fit']['fork_origin'])-receiver['fit']['wrist_position'])
    declared_fingers = {'human_finger'+str(f) for f in receiver.get('grasp_fingers',[1,2])}
    weight = float(model.body_mass[fork_id]) * 9.81
    events = json.loads((out / 'events.json').read_text())
    event_times = {e['after']: e['time'] for e in events}
    release_at = event_times.get('robot_release', float('inf'))
    samples = []
    initial_height = None
    with gzip.open(out / 'oracle_observations.jsonl.gz', 'rt') as stream:
        for line in stream:
            obs = json.loads(line)
            obj = obs['bodies']['fork']
            palm = obs['bodies']['right_hand_C_MC']
            wrist = obs['bodies']['human_wrist.L']
            origin = np.asarray(obj['position'])
            rotation = Rotation.from_quat(obj['quaternion_wxyz'], scalar_first=True)
            if planning:
                if initial_goal_error is None:
                    initial_pose=planning['initial_object_pose']
                    initial_goal_error=dict(position_m=float(np.linalg.norm(origin-initial_pose['position'])),orientation_rad=float((rotation*Rotation.from_quat(initial_pose['quaternion_wxyz'],scalar_first=True).inv()).magnitude()))
                receive_at=event_times.get('human_grip',float('inf'))
                if receive_at-.25-1e-7<=obs['time']<=receive_at+1e-7:
                    goal_samples.append(dict(position_error_m=float(np.linalg.norm(origin-goal_position)),orientation_error_rad=float((rotation*goal_rotation.inv()).magnitude())))
            initial_height = origin[2] if initial_height is None else initial_height
            fingers = set()
            human_fingers = set()
            robot_force = human_up = 0.0
            robot_wrong = human_wrong = external = False
            for contact in obs['contacts']:
                ids = [int(model.geom_bodyid[g]) for g in contact['geom_ids']]
                force = contact['wrench_contact_frame'][0]
                if fork_id not in ids or force <= 0:
                    continue
                k = ids.index(fork_id)
                other = model.body(ids[1-k]).name
                local = rotation.inv().apply(np.asarray(contact['position_world']) - origin)
                cross_section = abs(local[1]) <= .009 and abs(local[2]) <= .0035
                if other.startswith('right_'):
                    robot_force += force
                    robot_wrong |= not (-.007 <= local[0] <= .017 and cross_section)
                    if force > .05:
                        for name in ('thumb', 'index'):
                            if other.startswith('right_' + name + '_'):
                                fingers.add(name)
                elif other.startswith('human_'):
                    receiving = other.startswith('human_finger') and other.endswith('.L')
                    human_wrong |= not (receiving and .053 <= local[0] <= .132 and cross_section)
                    if receiving and force > .05:
                        human_fingers.add(other.split('-')[0])
                        human_up += contact['force_world'][2] * (1 if k == 1 else -1)
                else:
                    external = True
            direction = np.asarray(wrist['position']) - origin
            cosine = float(np.dot(rotation.apply([1, 0, 0]), direction) / max(np.linalg.norm(direction), 1e-12))
            human_grip = ('human_finger1' in human_fingers and len(human_fingers) >= 2 and declared_fingers.issubset(human_fingers)
                          and not human_wrong and cosine >= np.cos(np.deg2rad(30)))
            relative_speed = float(np.linalg.norm(np.asarray(obj['linear_velocity_world']) - wrist['linear_velocity_world']))
            angular_speed = float(np.linalg.norm(obj['angular_velocity_world']))
            support = human_grip and human_up >= .7 * weight and relative_speed < .05 and not external
            samples.append(dict(time=obs['time'], lift=float(origin[2]-initial_height),
                                neck_grip=fingers == {'thumb', 'index'} and not robot_wrong,
                                robot_force=robot_force, human_grip=human_grip, human_wrong=human_wrong,
                                human_up=human_up, support=support, external=external,
                                relative_speed=relative_speed, angular_speed=angular_speed,
                                palm=np.asarray(palm['position']), object=origin.copy()))

    with h5py.File(out / 'trajectory.h5') as trajectory:
        data = mujoco.MjData(model)
        for name in ('qpos', 'qvel', 'mocap_pos', 'mocap_quat'):
            getattr(data, name)[:] = trajectory['initial_' + name][()]
        mujoco.mj_forward(model, data)
        reset_penetration = min([c.dist for c in data.contact
                                 if fork_id in model.geom_bodyid[[c.geom1, c.geom2]]] + [0.])
        reset_robot_contact = any(fork_id in model.geom_bodyid[[c.geom1, c.geom2]] and
                                  any(model.body(int(model.geom_bodyid[g])).name.startswith(('right_', 'left_'))
                                      for g in (c.geom1, c.geom2)) for c in data.contact)
        finite = all(np.isfinite(trajectory[name][:]).all()
                     for name in ('qpos', 'qvel', 'mocap_pos', 'mocap_quat', 'time'))
        terminal_time = float(trajectory['terminal_time'][()])

    robot_human = robot_fixture = 0
    peak_human_force = peak_human_penetration = 0.0
    human_impulse = 0.0
    audit_times = []
    with gzip.open(out / 'physics_audit.jsonl.gz', 'rt') as stream:
        for line in stream:
            row = json.loads(line)
            audit_times.append(row['time'])
            robot_human += row['human_robot_contact_pairs']
            robot_fixture += row['robot_fixture_contact_pairs_excluding_floor']
            for contact in row['human_contact_measurements']['contacts']:
                peak_human_force = max(peak_human_force, contact['resultant_force_n'])
                peak_human_penetration = max(peak_human_penetration, contact['penetration_m'])
                human_impulse += contact['normal_impulse_ns']

    # Audit two full seconds of unsupported neck retention. The flow controller
    # carries during this evidence interval; the legacy controller holds still.
    pickup_end = event_times.get('present_handle', float('inf'))
    pickup_start = pickup_end if config.get('candidate',{}).get('pickup_flow') else pickup_end-2.
    pickup = [s for s in samples if pickup_start-1e-7 <= s['time'] < pickup_start+2.-1e-7]
    shared = [s for s in samples if release_at-.30-1e-7 <= s['time'] < release_at+1e-7]
    final = [s for s in samples if s['time'] >= terminal_time-2.-1e-7]
    release_sample = next((s for s in samples if s['time'] >= release_at-1e-7), None)
    audit_complete = (len(audit_times)==round(terminal_time/model.opt.timestep) and
                      len(audit_times)>0 and abs(audit_times[-1]-terminal_time)<1e-8 and
                      np.allclose(np.diff(np.r_[0.,audit_times]),model.opt.timestep,atol=1e-8,rtol=0))
    required = ['present_handle', 'human_grip', 'human_take_load', 'robot_release',
                'human_retention', 'retreat', 'complete']
    times = [event_times.get(name) for name in required]
    order = all(t is not None for t in times) and all(a < b for a, b in zip(times, times[1:]))
    checks = dict(
        valid_reset=bool(reset_penetration >= -1e-6 and not reset_robot_contact and finite),
        physical_pickup=bool(len(pickup) >= 100 and all(s['lift'] > .10 and s['neck_grip'] and not s['external'] for s in pickup)),
        human_support_before_release=bool(len(shared) >= 15 and all(s['support'] and s['neck_grip'] for s in shared)),
        robot_release=bool(len(final) >= 100 and all(s['robot_force'] < .02 for s in final)),
        human_retention=bool(len(final) >= 100 and all(s['support'] and s['relative_speed'] < .025 and s['angular_speed'] < .5 for s in final)),
        robot_retreat=bool(release_sample is not None and np.linalg.norm(samples[-1]['palm']-release_sample['palm']) > .12
                           and np.linalg.norm(samples[-1]['palm']-samples[-1]['object']) > .14),
        required_order=bool(order),
        no_forbidden_contacts=bool(audit_complete and robot_human == 0 and robot_fixture == 0 and not any(s['human_wrong'] for s in samples)),
        no_adhesion_or_attachments=bool(model.neq == 0 and not np.any(model.actuator_trntype == mujoco.mjtTrn.mjTRN_BODY)
                                       and model.opt.noslip_iterations == 0),
    )
    if planning:
        checks['declared_object_goal']=bool(initial_goal_error and initial_goal_error['position_m']<1e-8 and initial_goal_error['orientation_rad']<1e-8 and len(goal_samples)>=12 and all(x['position_error_m']<planning['goal']['position_tolerance_m'] and x['orientation_error_rad']<planning['goal']['orientation_tolerance_rad'] for x in goal_samples))
    replay = json.loads((out / 'replay.json').read_text()) if (out / 'replay.json').exists() else {}
    files = ['scene.xml', 'trajectory.h5', 'actions.json', 'human_inputs.json', 'report.json', 'replay.json',
             'oracle_observations.jsonl.gz', 'physics_audit.jsonl.gz', 'receiving_hand.py', 'full_fork_policy.py',
             'release_hand.py', 'convex_clearance.py', 'coordinated_fork_search.py', 'execution.json', 'source.py', 'events.json']
    if (out/'human_motion_checks.json').is_file():files.append('human_motion_checks.json')
    files += [str(p.relative_to(out)) for p in sorted((out/'source').glob('*.py'))]
    three = receiver.get('grasp_fingers') == [1,2,3]
    result = dict(schema_version=1, **checks, passed=all(checks.values()) and replay.get('passed') is True,
                  fresh_replay=replay.get('passed') is True, human_review='pending',
                  declared_receiving_fingers=sorted(declared_fingers),
                  measurements=dict(physics_audit_complete=bool(audit_complete),physics_audit_samples=len(audit_times),reset_penetration_m=reset_penetration, human_peak_contact_force_n=peak_human_force,
                                    human_normal_impulse_ns=human_impulse, human_peak_penetration_m=peak_human_penetration,
                                    final_hold_samples=len(final),pickup_hold_samples=len(pickup),
                                    pickup_hold_window_s=[pickup_start,pickup_start+2.] if np.isfinite(pickup_end) else None),
                  presentation=dict(title='Palm-down pickup and three-finger handle transfer' if three else 'Top-down fork pickup and handle-first transfer', object='Free 40 g fork; blue handle marker.',
                                    human_action='Approaches from the side, grips the handle with thumb, index and middle, takes the weight, and retains the fork after the robot withdraws.' if three else 'Approaches over the handle tip with a constrained arm, pinches the handle with thumb and index, and holds it while the robot releases.',
                                    robot_action='Grasps the neck from above, presents the handle, opens after support, then retreats.',
                                    outcome='Full physical sequence passed.' if all(checks.values()) else 'Incomplete physical sequence; see failed checks.'),
                  artifact_sha256={name: hashlib.sha256((out/name).read_bytes()).hexdigest() for name in files if (out/name).exists()})
    if planning:result['object_goal_evidence']=dict(initial_pose_error=initial_goal_error,presentation_samples=len(goal_samples),maximum_position_error_m=max((x['position_error_m'] for x in goal_samples),default=None),maximum_orientation_error_rad=max((x['orientation_error_rad'] for x in goal_samples),default=None),final_owner_verified_by=['human_retention','robot_release','robot_retreat'],goal=planning['goal'])
    (out / 'handover_checks.json').write_text(json.dumps(result, indent=2))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('episode')
    result = audit(parser.parse_args().episode)
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result['passed'] else 2)
