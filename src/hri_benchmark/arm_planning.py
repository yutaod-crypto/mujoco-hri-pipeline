"""Task-independent MuJoCo arm proposals and command sampling.

The adapter supplies joint roles, reference posture, task frame and collision
partners. No task IDs, plate geometry, G1 joint names or human schedules are used.
Supported scope: free reach, free retreat and isolated palm rotation. Loaded
transport and contact transitions remain the task controller's responsibility.
"""
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from .arm_posture import ARM_JOINTS, elbow_geometry
from .checkpoints import model_digest
from .pose_contract import lowered_points
from .joint_roles import fit_pose_frame, transport_reach, transport_retreat, try_wrist_roll, sampled_speed_duration, smooth_fraction


class ArmKinematics:
    def __init__(self, model, spec, scene_joints=None, scene_state=None):
        self.model, self.data = model, mujoco.MjData(model)
        for name, values in (scene_state or {}).items():
            if name not in ('qpos', 'mocap_pos', 'mocap_quat'):
                raise ValueError('Kinematic snapshot supports qpos, mocap_pos and mocap_quat')
            target = getattr(self.data, name)
            if target.size == 0 and np.size(values) == 0:
                continue
            if np.shape(values) != target.shape or not np.isfinite(values).all():
                raise ValueError('Snapshot shape or values do not match model: '+name)
            target[:] = values
        mujoco.mj_normalizeQuat(model, self.data.qpos)
        if model.nmocap:
            norms = np.linalg.norm(self.data.mocap_quat, axis=1)
            if np.any(norms < 1e-8):
                raise ValueError('Invalid mocap quaternion')
            self.data.mocap_quat[:] /= norms[:, None]
        roles = spec['joints']
        if set(roles) != set(ARM_JOINTS):
            raise ValueError('Map all seven shoulder/elbow/wrist roles explicitly')
        self.names = [roles[role] for role in ARM_JOINTS]
        if len(set(self.names)) != 7:
            raise ValueError('Each role must map to a different joint')
        self.ids = np.array([model.joint(name).id for name in self.names])
        if np.any(model.jnt_type[self.ids] != int(mujoco.mjtJoint.mjJNT_HINGE)) or not np.all(model.jnt_limited[self.ids]):
            raise ValueError('This adapter supports seven bounded hinge joints')
        self.qa = model.jnt_qposadr[self.ids]
        self.lo, self.hi = model.jnt_range[self.ids, 0].copy(), model.jnt_range[self.ids, 1].copy()
        self.frames = {role: model.body(spec['frames'][role]).id for role in
                       ('palm', 'shoulder', 'elbow', 'wrist', 'torso')}
        self.initial = self.data.qpos.copy()
        for name, value in (scene_joints or {}).items():
            joint = model.joint(name)
            if (model.jnt_type[joint.id] != int(mujoco.mjtJoint.mjJNT_HINGE) or
                    not np.isfinite(value) or not model.jnt_range[joint.id, 0] <= value <= model.jnt_range[joint.id, 1]):
                raise ValueError('Scene reset needs finite bounded hinge values: '+name)
            self.initial[joint.qposadr[0]] = value

    def forward(self, q):
        self.data.qpos[:] = self.initial
        self.data.qpos[self.qa] = q
        mujoco.mj_kinematics(self.model, self.data)
        body = self.frames['palm']
        return self.data.xpos[body].copy(), self.data.xmat[body].reshape(3, 3).copy()

    def posture(self, q):
        self.forward(q)
        s, e, w = [self.data.xpos[self.frames[name]] for name in ('shoulder', 'elbow', 'wrist')]
        offset = self.data.xmat[self.frames['torso']].reshape(3, 3).T @ (e-s)
        return dict(bend_deg=float(np.degrees(elbow_geometry(s, e, w)['bend_rad'])),
                    elevation_deg=float(np.degrees(np.arccos(np.clip(-offset[2]/np.linalg.norm(offset), -1, 1)))),
                    elbow_offset_torso_m=offset.tolist())


def sample_joint_plan(plan, elapsed_s):
    """Sample an admitted proposal as position targets; never write simulator state.

    The task controller must enforce admission and current-state human/contact
    gates. This sampler is not an emergency stop, dynamics controller or grasp gate.
    """
    if not np.isfinite(elapsed_s) or elapsed_s < 0:
        raise ValueError('Nonnegative finite elapsed time required')
    duration = plan['duration_s']
    if not np.isfinite(duration) or duration <= 0 or plan['interpolation'] != 'quintic_progress_linear_joint_interpolation':
        raise ValueError('Invalid duration or unsupported interpolation')
    u = float(smooth_fraction(elapsed_s/duration))
    grid, values = np.asarray(plan['progress']), np.asarray(plan['joint_positions_rad'])
    if (grid.ndim != 1 or len(grid) < 2 or values.shape != (len(grid), len(plan['joint_names'])) or
            not np.isfinite(grid).all() or not np.isfinite(values).all() or
            grid[0] != 0 or grid[-1] != 1 or np.any(np.diff(grid) <= 0)):
        raise ValueError('Invalid sampled joint plan')
    targets = dict(zip(plan['joint_names'], [float(np.interp(u, grid, values[:, j])) for j in range(values.shape[1])]))
    for name, endpoints in plan.get('finger_preshape', {}).items():
        if name in targets or np.shape(endpoints) != (2,) or not np.isfinite(endpoints).all():
            raise ValueError('Invalid finger preshape in plan')
        targets[name] = float((1-u)*endpoints[0]+u*endpoints[1])
    return targets


def plan_arm(request, base_directory):
    """Plan one explicitly scoped arm primitive from a serializable request.

    Static contact screening uses the current scene snapshot at sampled poses.
    It is not swept-distance certification or prediction of moving human arms.
    Full-arm swept admission, physical execution and replay remain mandatory.
    """
    if request.get('schema') != 'hri-arm-request-v1':
        raise ValueError('Unknown arm request schema')
    intent = request['intent']
    if intent not in ('reach', 'retreat', 'palm_flip'):
        raise ValueError('Only free reach, free retreat and isolated palm flip are supported')
    source = (Path(base_directory)/request['model']).resolve()
    model = mujoco.MjModel.from_xml_path(str(source))
    arm = ArmKinematics(model, request['arm'], request.get('scene_joints_rad'), request.get('scene_state'))
    start = np.asarray(request['start_joints_rad'], float)
    if start.shape != (7,) or not np.isfinite(start).all() or np.any(start < arm.lo) or np.any(start > arm.hi):
        raise ValueError('Starting posture outside actual joint limits')
    count = request.get('samples', 61)
    if not isinstance(count, int) or isinstance(count, bool) or count < 3 or count > 1001:
        raise ValueError('Choose 3..1001 samples for one bounded proposal')
    u = np.linspace(0., 1., count)
    decisions = []
    goal = request['goal']
    if intent == 'palm_flip':
        if set(goal) != {'quaternion_wxyz'}:
            raise ValueError('Palm flip accepts orientation only; position and other joints stay fixed')
        rotation = Rotation.from_quat(goal['quaternion_wxyz'], scalar_first=True).as_matrix()
        q, report = try_wrist_roll(start, rotation, arm.forward, arm.lo, arm.hi, samples=count)
        decisions.append(report)
        frame_passed = report['kinematic_passed']
    else:
        if not request.get('reference_provenance'):
            raise ValueError('Declare where the selected posture came from; do not infer human-likeness')
        if set(goal) == {'joints_rad'}:
            end = np.asarray(goal['joints_rad'], float)
            frame_passed = end.shape == (7,) and np.isfinite(end).all() and np.all(end >= arm.lo) and np.all(end <= arm.hi)
            if not frame_passed:
                raise ValueError('Selected goal posture outside actual joint limits')
            decisions.append(dict(method='explicit_selected_posture', reference=request['reference_provenance']))
        elif set(goal) == {'position_world_m', 'quaternion_wxyz'}:
            reference = np.asarray(request['posture_reference_rad'], float)
            active = [ARM_JOINTS.index(name) for name in request['active_joint_roles']]
            end, report = fit_pose_frame(goal['position_world_m'],
                                        Rotation.from_quat(goal['quaternion_wxyz'], scalar_first=True).as_matrix(),
                                        start, reference, arm.lo, arm.hi, arm.forward, active_indices=active,
                                        posture_weights=request.get('posture_weights'),
                                        continuity_weights=request.get('continuity_weights'))
            decisions.append(report); frame_passed = report['kinematic_passed']
        else:
            raise ValueError('Goal must be selected joints or a full world-frame palm pose')
        # Reach and retreat both preserve the selected elbow branch. The adapter
        # must select a suitable nearby lowered rest pose for retreat.
        connect = transport_reach if intent == 'reach' else transport_retreat
        q = connect(start, end, u, alignment_start=request.get('alignment_start_fraction', .2))
    features = [arm.posture(row) for row in q]
    limits = request['posture_limits']
    if (not np.isfinite(list(limits.values())).all() or
            not 0 < limits['minimum_elbow_bend_deg'] < 180 or
            not 0 < limits['maximum_elevation_deg'] <= 180 or
            limits.get('maximum_elbow_outward_m', 1) <= 0 or
            not 0 < limits.get('maximum_wrist_bend_deg', 180) <= 180):
        raise ValueError('Finite positive geometric posture limits required')
    minimum_bend = min(f['bend_deg'] for f in features)
    maximum_elevation = max(f['elevation_deg'] for f in features)
    elbow_checks = dict(elbow_bend=minimum_bend >= limits['minimum_elbow_bend_deg'],
                        upper_arm_elevation=maximum_elevation <= limits['maximum_elevation_deg'])
    wrist_bend = float(np.degrees(abs(q[:, 5:7]).max()))
    if 'maximum_wrist_bend_deg' in limits:
        elbow_checks['wrist_bend'] = wrist_bend <= limits['maximum_wrist_bend_deg']
    if 'maximum_elbow_outward_m' in limits:
        axis = np.asarray(request['arm']['outward_axis_torso'], float)
        if axis.shape != (3,) or not np.isfinite(axis).all() or not np.isclose(np.linalg.norm(axis), 1.):
            raise ValueError('Declare a unit outward axis in the torso frame')
        outward = max(np.dot(f['elbow_offset_torso_m'], axis) for f in features)
        elbow_checks['elbow_outward'] = bool(outward <= limits['maximum_elbow_outward_m'])
    collision = request['collision_screen']
    def geometry_set(role):
        selected = {model.geom(name).id for name in collision.get(role+'_geoms', [])}
        bodies = {model.body(name).id for name in collision.get(role+'_bodies', [])}
        # Opt-in subtree selection includes every inactive finger/tool descendant.
        # Keep the existing direct-body contract for previously released requests.
        roots = {model.body(name).id for name in collision.get(role+'_subtrees', [])}
        for body in range(1, model.nbody):
            ancestor = body
            while ancestor:
                if ancestor in roots:
                    bodies.add(body)
                    break
                ancestor = int(model.body_parentid[ancestor])
        if 0 in roots:
            bodies.update(range(model.nbody))
        selected.update(g for g in range(model.ngeom) if model.geom_bodyid[g] in bodies
                        and (model.geom_contype[g] or model.geom_conaffinity[g]))
        return selected
    moving, obstacles = geometry_set('moving'), geometry_set('obstacle')
    if not moving or not obstacles or moving & obstacles:
        raise ValueError('Explicit disjoint moving/obstacle collision geometry sets required')
    if any(not model.geom_contype[g] and not model.geom_conaffinity[g] for g in moving | obstacles):
        raise ValueError('Collision screen cannot use collision-disabled visual geometry')
    margin = collision.get('minimum_clearance_m', 0.)
    if not np.isfinite(margin) or margin < 0:
        raise ValueError('Nonnegative finite static clearance required')
    contacts = []
    fingers = request.get('finger_preshape', {})
    for name, endpoints in fingers.items():
        j = model.joint(name)
        if (j.id in arm.ids or model.jnt_type[j.id] != int(mujoco.mjtJoint.mjJNT_HINGE) or not model.jnt_limited[j.id] or
                np.shape(endpoints) != (2,) or not np.isfinite(endpoints).all() or
                np.any(np.asarray(endpoints) < model.jnt_range[j.id, 0]) or
                np.any(np.asarray(endpoints) > model.jnt_range[j.id, 1])):
            raise ValueError('Invalid bounded finger preshape: '+name)
    for i, row in enumerate(q):
        arm.forward(row)
        for name, endpoints in fingers.items():
            arm.data.qpos[model.joint(name).qposadr[0]] = (1-u[i])*endpoints[0]+u[i]*endpoints[1]
        mujoco.mj_kinematics(model, arm.data)
        # Query every declared pair explicitly, including pairs that dynamics
        # masks or adjacent-body filtering might otherwise omit. Meshes use
        # MuJoCo's collision representation, not their rendered concave surface.
        for a in sorted(moving):
            for b in sorted(obstacles):
                distance = mujoco.mj_geomDistance(model, arm.data, a, b, max(margin, 1e-6), None)
                if distance < margin:
                    contacts.append(dict(sample=i, geom_ids=[a, b], geoms=[model.geom(a).name, model.geom(b).name],
                                         signed_distance_m=float(distance), clearance_shortfall_m=float(margin-distance)))
    timed = np.column_stack([q]+[(1-u)*ends[0]+u*ends[1] for ends in fingers.values()])
    duration = sampled_speed_duration(timed, u, request['maximum_joint_speed_rad_s'], quintic=True)
    checks = dict(task_frame=bool(frame_passed), joint_bounds=bool(np.all(q >= arm.lo) and np.all(q <= arm.hi)),
                  no_sampled_static_contacts=not contacts, **elbow_checks)
    lowered_pose = None
    if 'lowered_pose' in request:
        contract = request['lowered_pose']
        before, after = arm.forward(q[0])[0], arm.forward(q[-1])[0]
        lowered_pose = lowered_points({'palm': after}, {'palm': before},
            maximum_heights={'palm': contract['maximum_height_m']},
            minimum_drop=contract['minimum_drop_m'],
            upward_axis=contract.get('upward_axis', [0., 0., 1.]),
            height_origin=contract.get('height_origin', [0., 0., 0.]))
        checks['lowered_pose'] = lowered_pose['passed']
    plan = dict(schema='hri-arm-plan-v1', intent=intent, joint_names=arm.names, progress=u.tolist(),
                joint_positions_rad=q.tolist(), duration_s=duration,
                interpolation='quintic_progress_linear_joint_interpolation', finger_preshape=fingers,
                physical_admission=False, full_task_success=False)
    report = dict(geometry_candidate_passed=all(checks.values()), checks=checks, decisions=decisions,
                  minimum_elbow_bend_deg=minimum_bend, maximum_elevation_deg=maximum_elevation,
                  maximum_wrist_bend_deg=wrist_bend,
                  joint_travel_deg=np.degrees(abs(np.diff(q, axis=0)).sum(axis=0)).tolist(),
                  contacts=contacts, collision_scope='explicit geom distances for declared pairs at sampled poses in one static snapshot',
                  minimum_clearance_m=margin, self_collision_checked=False,
                  screened_geom_ids=dict(moving=sorted(moving), obstacles=sorted(obstacles)),
                  moving_humans_checked=False, loaded_object_checked=False, physical_admission=False,
                  human_review='pending', request_sha256=hashlib.sha256(json.dumps(request, sort_keys=True).encode()).hexdigest(),
                  model_xml_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                  compiled_model_sha256=model_digest(model))
    if lowered_pose is not None:
        report['lowered_pose'] = lowered_pose
    return plan, report
