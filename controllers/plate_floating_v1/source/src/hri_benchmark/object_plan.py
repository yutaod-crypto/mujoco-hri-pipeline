"""Object-relative planning primitives for the calibrated fork grasp library.

All probes use scratch simulation data. Only robot joint commands execute motion.
Numbers below are local engineering bounds, not biomechanical safety standards.
"""
from copy import deepcopy
import numpy as np
from scipy.spatial.transform import Rotation as R


def validate_request(request, candidate_count):
    expected = {'initial_object_pose', 'grasp_indices', 'handover_offsets_m',
                'max_physics_attempts', 'goal'}
    if not isinstance(request, dict) or set(request) != expected:
        raise ValueError('Missing or unknown object planning fields')
    pose = request['initial_object_pose']
    if set(pose) != {'position', 'quaternion_wxyz'}:
        raise ValueError('Object reset needs position and quaternion_wxyz')
    p, q = np.asarray(pose['position'], float), np.asarray(pose['quaternion_wxyz'], float)
    if p.shape != (3,) or q.shape != (4,) or not np.isfinite(np.r_[p,q]).all() or abs(np.linalg.norm(q)-1) > 1e-8:
        raise ValueError('Invalid initial object pose')
    # This support adapter moves ordinary rests on the same horizontal counter.
    if np.linalg.norm(R.from_quat(q, scalar_first=True).apply([0,0,1])-[0,0,1]) > 1e-8:
        raise ValueError('Supported fork resets must be horizontal; tilted rests need another adapter')
    indices = request['grasp_indices']
    if not indices or len(set(indices)) != len(indices) or any(type(i) is not int or not 0 <= i < candidate_count for i in indices):
        raise ValueError('Invalid grasp library indices')
    offsets = np.asarray(request['handover_offsets_m'], float)
    if offsets.ndim != 2 or offsets.shape[1] != 3 or not 1 <= len(offsets) <= 25 or not np.isfinite(offsets).all() or np.max(np.linalg.norm(offsets, axis=1)) > .05:
        raise ValueError('Handover search must contain 1–25 finite offsets within 5 cm')
    attempts = request['max_physics_attempts']
    if type(attempts) is not int or not 1 <= attempts <= 10:
        raise ValueError('Physics search budget must be 1–10 attempts')
    goal = request['goal']
    if set(goal) != {'robot_region','human_region','final_owner','position_tolerance_m','orientation_tolerance_rad'}:
        raise ValueError('Unknown or missing object goal fields')
    if (goal['robot_region'], goal['human_region'], goal['final_owner']) != ('neck','handle','human'):
        raise ValueError('Fork goal requires robot neck grasp and human handle ownership')
    for key, maximum in [('position_tolerance_m',.04),('orientation_tolerance_rad',.35)]:
        value = goal[key]
        if type(value) not in (int,float) or not np.isfinite(value) or not 0 < value <= maximum:
            raise ValueError('Invalid object goal tolerance: '+key)
    return request


def retarget_candidate(template, pose):
    """Keep the calibrated palm/fingers in object coordinates at a new reset."""
    c = deepcopy(template)
    old_p = np.asarray(template['position'])
    old_R = R.from_quat(template.get('object_quaternion',[1,0,0,0]),scalar_first=True).as_matrix()
    new_R = R.from_quat(pose['quaternion_wxyz'],scalar_first=True).as_matrix()
    delta_R = new_R @ old_R.T
    c['position'] = list(pose['position'])
    c['object_quaternion'] = list(pose['quaternion_wxyz'])
    # Avoid roundoff changes for the exact calibrated reset.
    if np.array_equal(delta_R, np.eye(3)) and np.array_equal(old_p, pose['position']):
        return c
    c['palm_position'] = (np.asarray(pose['position']) + delta_R @ (np.asarray(template['palm_position'])-old_p)).tolist()
    c['palm_quaternion'] = (R.from_matrix(delta_R) * R.from_quat(template['palm_quaternion'],scalar_first=True)).as_quat(scalar_first=True).tolist()
    c['approach_offset'] = (delta_R @ np.asarray(template['approach_offset'])).tolist()
    c['retargeted'] = True
    return c


def resolve_inputs(candidates, receiver, request, selection):
    validate_request(request, len(candidates))
    if set(selection) != {'candidate_index','handover_offset_m'}:
        raise ValueError('Unknown selection fields')
    index = selection['candidate_index']
    offset = selection['handover_offset_m']
    if index not in request['grasp_indices'] or offset not in request['handover_offsets_m']:
        raise ValueError('Selected grasp/receiving pose is outside the declared search')
    c = retarget_candidate(candidates[index], request['initial_object_pose'])
    h = deepcopy(receiver)
    h['wrist_goal'] = (np.asarray(h['wrist_goal']) + offset).tolist()
    return c, h


class GraspTracker:
    """Deadbanded, rate-bounded correction of the measured fork-to-palm transform.

    Large drift fails the proposal. Small settling stays inside the deadband;
    corrections affect palm targets only, never object states or contact forces.
    """
    def __init__(self, position, rotation):
        self.initial_p = np.asarray(position).copy()
        self.initial_R = np.asarray(rotation).copy()
        self.p, self.rotation = self.initial_p.copy(), self.initial_R.copy()
        self.corrections = 0

    def update(self, position, rotation, dt):
        p, rot = np.asarray(position), np.asarray(rotation)
        displacement = float(np.linalg.norm(p-self.initial_p))
        angle = float(R.from_matrix(rot @ self.initial_R.T).magnitude())
        if not np.isfinite(np.r_[p, rot.ravel(), dt]).all() or dt <= 0:
            raise ValueError('Invalid grasp tracking observation')
        if displacement > .015 or angle > .52:
            raise ValueError('Grasp drift exceeds the bounded correction envelope')
        delta = p-self.p
        turn = R.from_matrix(rot @ self.rotation.T).as_rotvec()
        changed = False
        if np.linalg.norm(delta) > .004:
            self.p += delta * min(1., .01*dt/np.linalg.norm(delta))
            changed = True
        if np.linalg.norm(turn) > .30:
            self.rotation = R.from_rotvec(turn * min(1., .10*dt/np.linalg.norm(turn))).as_matrix() @ self.rotation
            changed = True
        self.corrections += int(changed)
        return dict(grasp_drift_m=displacement, grasp_drift_rad=angle,
                    grasp_correction_steps=self.corrections,
                    grasp_translation_correction_m=float(np.linalg.norm(self.p-self.initial_p)),
                    grasp_rotation_correction_rad=float(R.from_matrix(self.rotation@self.initial_R.T).magnitude()))


def goal_pose(receiver):
    rot = R.from_quat(receiver['fork_quaternion'],scalar_first=True).as_matrix()
    fit = receiver['fit']
    pos = np.asarray(receiver['wrist_goal']) + rot @ (np.asarray(fit['fork_origin'])-fit['wrist_position'])
    return pos, rot


def screen_configuration(env, candidate):
    """Sample robot approach/transport and the anatomical human reach together.

    Geometric feasibility only: contact/load transfer still needs a full rollout.
    Approximate the carried transform before pickup; execution measures it again.
    """
    import mujoco
    m, d, h = env.model, env.data, env.human
    saved = {k:getattr(d,k).copy() for k in ('qpos','qvel','mocap_pos','mocap_quat')}
    last_ik = deepcopy(env.last_ik)
    arm = env.arm['right']; hand = env.hand['right']
    errors, orientations, paths, forbidden = [], [], [], []
    human_geoms = np.array([g for g in range(m.ngeom) if env.geom_categories[g]=='human' and m.geom_contype[g]],int)
    fixtures = np.array([g for g in range(m.ngeom) if env.geom_categories[g]=='fixture' and m.geom(g).name!='floor' and m.geom_contype[g]],int)
    def collision_check(phase):
        for ct in d.contact:
            cats = {env.geom_categories[ct.geom1],env.geom_categories[ct.geom2]}
            if cats in ({'robot','human'},{'robot','fixture'}) and ct.dist < -1e-6 and 'floor' not in (m.geom(ct.geom1).name,m.geom(ct.geom2).name):
                forbidden.append([phase,m.geom(ct.geom1).name,m.geom(ct.geom2).name,float(ct.dist)])
        distances = np.linalg.norm(d.geom_xpos[human_geoms,None,:]-d.geom_xpos[fixtures][None,:,:],axis=2)
        near = distances < m.geom_rbound[human_geoms,None]+m.geom_rbound[fixtures][None,:]
        for hi,fi in np.argwhere(near):
            a,b=int(human_geoms[hi]),int(fixtures[fi])
            gap=float(mujoco.mj_geomDistance(m,d,a,b,.002,None))
            if gap < -1e-6: forbidden.append([phase,m.geom(a).name,m.geom(b).name,gap])
    try:
        palm_R = R.from_quat(candidate['palm_quaternion'],scalar_first=True).as_matrix()
        object_R = R.from_quat(candidate.get('object_quaternion',[1,0,0,0]),scalar_first=True).as_matrix()
        local_p = palm_R.T @ (np.asarray(candidate['position'])-candidate['palm_position'])
        local_R = palm_R.T @ object_R
        goal_p, goal_R = goal_pose(h.spec)
        start = np.asarray(candidate['position']) + [0,0,.12]
        rv = R.from_matrix(goal_R @ object_R.T).as_rotvec()
        for phase in ('approach','transport'):
            path=[]
            for u in np.linspace(0,1,25):
                if phase=='approach':
                    p=np.asarray(candidate['palm_position'])+(1-u)*np.asarray(candidate['approach_offset']); rot=palm_R
                    h.apply(m,d,0.);d.qpos[hand.qa]=candidate['q']
                else:
                    ref_R=R.from_rotvec(u*rv).as_matrix()@object_R
                    rot=ref_R@local_R.T;p=start+(goal_p-start)*u-rot@local_p
                    h.apply(m,d,3.);d.qpos[hand.qa]=candidate['closed_q']
                d.qpos[arm['qa']]=env.ik('right',p,R.from_matrix(rot).as_quat(scalar_first=True));mujoco.mj_forward(m,d)
                errors.append(env.last_ik['right']['position_error_m']);orientations.append(env.last_ik['right']['orientation_error_rad'])
                path.append(d.qpos[arm['qa']].tolist());collision_check(phase)
            paths.append(path)
        # Position AND orientation of every alignment waypoint, on bounded axes.
        from .human_arm import move_receiver
        probe_h=deepcopy(h)
        move_receiver(probe_h,probe_h.wrist_position,goal_R@np.asarray(h.fit['wrist_rotation']),4.,.8,arch=h.spec.get('alignment_arch_m',0.))
        for t in np.linspace(0,4.+probe_h.alignment_duration,45):
            probe_h.apply(m,d,float(t));mujoco.mj_forward(m,d);collision_check('human_reach')
        q=np.asarray(paths[-1]);travel=float(np.sum(np.linalg.norm(np.diff(q,axis=0),axis=1)))
        return dict(passed=bool(max(errors)<.006 and max(orientations)<.04 and not forbidden),
                    maximum_robot_position_error_m=max(errors),maximum_robot_orientation_error_rad=max(orientations),
                    forbidden_geometry=forbidden[:20],robot_joint_path_travel_rad=travel,
                    human_alignment_duration_s=probe_h.alignment_duration,
                    goal_object_pose=dict(position=goal_p.tolist(),quaternion_wxyz=R.from_matrix(goal_R).as_quat(scalar_first=True).tolist()),
                    sampled_robot_waypoints=50,sampled_human_waypoints=45,
                    scope='Sampled geometry and anatomical IK; full physical forecast required')
    finally:
        for k,v in saved.items():getattr(d,k)[:]=v
        env.last_ik=last_ik;mujoco.mj_forward(m,d)
