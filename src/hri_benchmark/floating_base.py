"""Experimental double-support controller. No base actuation or virtual support.

This small CPU controller tracks slow in-place references using constrained inverse
dynamics. It is not a walking policy, a hardware controller or a contact-grasp gate.
"""
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation


def joint_friction_forces(model, data):
    """Measured joint-friction loss only; exclude contact and limit constraints."""
    forces = np.where(data.efc_type == int(mujoco.mjtConstraint.mjCNSTR_FRICTION_DOF),
                      data.efc_force, 0.)
    generalized = np.zeros(model.nv)
    mujoco.mj_mulJacTVec(model, data, generalized, forces)
    return generalized


def measured_object_load(model, data, object_body, receiving_bodies):
    """Return the measured object-contact wrench on selected robot bodies.

    This is inverse-dynamics feedforward, not a force applied to the simulator.
    Human, fixture, foot and self contacts cannot enter through this selector.
    """
    receiving_bodies = set(receiving_bodies)
    result = np.zeros(model.nv)
    if object_body in receiving_bodies:
        raise ValueError('Payload and receiving bodies must be disjoint')
    for i, contact in enumerate(data.contact):
        pair = model.geom_bodyid[[contact.geom1, contact.geom2]]
        if object_body not in pair:
            continue
        other = 1 if pair[0] == object_body else 0
        body = int(pair[other])
        if body not in receiving_bodies:
            continue
        wrench = np.zeros(6)
        mujoco.mj_contactForce(model, data, i, wrench)
        rotation = contact.frame.reshape(3, 3).T
        sign = 1 if other == 1 else -1
        mujoco.mj_applyFT(model, data, sign*rotation@wrench[:3],
                          sign*rotation@wrench[3:], contact.pos, body, result)
    return result


def robot_bodies(model, root='pelvis'):
    root = model.body(root).id
    selected = []
    for body in range(1, model.nbody):
        parent = body
        while parent and parent != root:
            parent = model.body_parentid[parent]
        if parent == root:
            selected.append(body)
    return np.array(selected, int)


def floating_variant(source, destination):
    """Create a separate free-base scene with original masses/friction/effort caps."""
    source, destination = Path(source), Path(destination)
    if destination.exists():
        raise ValueError('Preserve variants; use a fresh scene path')
    original = mujoco.MjModel.from_xml_path(str(source))
    tree = ET.parse(source); root = tree.getroot()
    if root.findall('.//include') or root.find('keyframe') is not None:
        raise ValueError('Use an expanded source without keyframes; reset by named joints')
    compiler = root.find('compiler')
    for asset in root.findall('./asset/*'):
        name = asset.get('file')
        if not name or Path(name).is_absolute():
            continue
        directory = '' if compiler is None else compiler.get(
            'meshdir' if asset.tag == 'mesh' else 'texturedir', compiler.get('assetdir', ''))
        asset.set('file', str((source.parent/directory/name).resolve()))
    root.set('model', 'experimental_G1_W01_unassisted_double_support')
    pelvis = root.find("worldbody/body[@name='pelvis']")
    if pelvis is None:
        raise ValueError('Expected a top-level G1 pelvis body')
    if pelvis.find('freejoint') is not None:
        raise ValueError('Expected the anchored source model')
    ET.SubElement(pelvis, 'freejoint', name='robot_floating_base')
    for body in pelvis.iter('body'):
        body.set('gravcomp', '0')
    bodies = set(robot_bodies(original))
    robot_joints = {original.joint(j).name for j in range(original.njnt)
                    if original.jnt_bodyid[j] in bodies}
    actuators = root.find('actuator')
    for entry in list(actuators):
        if entry.get('joint') not in robot_joints:
            continue
        aid = original.actuator(entry.get('name')).id
        if not original.actuator_forcelimited[aid]:
            raise ValueError('Explicit original actuator effort limits required')
        limits = original.actuator_forcerange[aid]
        index = list(actuators).index(entry); actuators.remove(entry)
        actuators.insert(index, ET.Element('motor', name=entry.get('name'),
                         joint=entry.get('joint'), gear='1',
                         ctrllimited='true', ctrlrange=' '.join(map(str, limits)),
                         forcelimited='true', forcerange=' '.join(map(str, limits))))
    destination.parent.mkdir(parents=True, exist_ok=True)
    tree.write(destination)
    return mujoco.MjModel.from_xml_path(str(destination))


class DoubleSupportController:
    """QP inverse dynamics with unilateral friction-limited foot forces.

    The pelvis has six unactuated dynamics equations. All commands are existing
    joint actuator torques. Foot-contact acceleration constraints and COM feedback
    are local standing assumptions; loss of support must terminate the experiment.
    """
    def __init__(self, model, data, *, compensate_joint_friction=False):
        self.m = model
        self.compensate_joint_friction = bool(compensate_joint_friction)
        self.root = model.body('pelvis').id
        bodies = set(robot_bodies(model))
        if model.neq or np.any(model.body_mocapid[list(bodies)] >= 0):
            raise ValueError('This isolated adapter disallows equality constraints or a mocap robot')
        if np.any(data.xfrc_applied) or np.any(data.qfrc_applied):
            raise ValueError('Applied support forces are not allowed')
        if np.any(model.body_gravcomp[list(bodies)] != 0):
            raise ValueError('Floating robot must not use body gravity compensation')
        base = model.joint('robot_floating_base')
        if base.type[0] != int(mujoco.mjtJoint.mjJNT_FREE):
            raise ValueError('A free pelvis is required')
        self.base_qa = int(base.qposadr[0]); self.base_da = int(base.dofadr[0])
        self.aids = np.array([a for a in range(model.nu)
                             if model.actuator_trntype[a] == int(mujoco.mjtTrn.mjTRN_JOINT)
                             and model.jnt_bodyid[model.actuator_trnid[a, 0]] in bodies])
        self.jids = model.actuator_trnid[self.aids, 0]
        if len(set(self.jids)) != len(self.jids) or np.any(model.jnt_type[self.jids] != int(mujoco.mjtJoint.mjJNT_HINGE)):
            raise ValueError('One torque actuator per bounded robot hinge required')
        if (np.any(model.actuator_biastype[self.aids] != int(mujoco.mjtBias.mjBIAS_NONE)) or
                np.any(model.actuator_gaintype[self.aids] != int(mujoco.mjtGain.mjGAIN_FIXED)) or
                np.any(model.actuator_gainprm[self.aids, 0] != 1) or
                np.any(model.actuator_gear[self.aids, 0] != 1) or
                not np.all(model.actuator_forcelimited[self.aids])):
            raise ValueError('Unit-gear bounded torque motors required')
        self.qa = model.jnt_qposadr[self.jids]
        self.dofs = np.r_[np.arange(self.base_da, self.base_da+6), model.jnt_dofadr[self.jids]]
        self.n = len(self.dofs)
        self.feet = [model.body(s+'_ankle_roll_link').id for s in ('left', 'right')]
        self.foot_geoms = [[g for g in range(model.ngeom) if model.geom_bodyid[g] == b
                           and model.geom_type[g] == int(mujoco.mjtGeom.mjGEOM_SPHERE)
                           and (model.geom_contype[g] or model.geom_conaffinity[g])]
                          for b in self.feet]
        if any(len(gs) != 4 for gs in self.foot_geoms):
            raise ValueError('This G1 adapter expects four sole contacts per foot')
        self.contact_geoms = sum(self.foot_geoms, [])
        self.foot_positions = data.xpos[self.feet].copy()
        self.foot_rotations = data.xmat[self.feet].reshape(2, 3, 3).copy()
        self.reference = mujoco.MjData(model)
        self.mass = np.zeros((model.nv, model.nv))
        self.weights = np.ones(self.n)
        for i, joint in enumerate(self.jids):
            name = model.joint(int(joint)).name
            if any(x in name for x in ('shoulder', 'elbow', 'wrist')):
                self.weights[6+i] = 5.
            elif any(x in name for x in ('thumb', 'index', 'middle', 'ring', 'pinky')):
                self.weights[6+i] = .2
        self.weights[:6] = .1

    def jacobian(self, data, body, point=None, derivative=False):
        p = np.zeros((3, self.m.nv)); r = np.zeros_like(p)
        if point is None:
            point = data.xpos[body]
        fn = mujoco.mj_jacDot if derivative else mujoco.mj_jac
        fn(self.m, data, p, r, point, body)
        return np.vstack([p, r])[:, self.dofs]

    def command(self, data, reference_qpos, reference_qvel=None, reference_qacc=None,
                *, actuator_efforts=None, measured_load=None):
        import quadprog
        if np.any(data.xfrc_applied) or np.any(data.qfrc_applied):
            raise ValueError('Applied support forces are not allowed')
        m, n = self.m, self.n
        self.reference.qpos[:] = reference_qpos
        v = data.qvel[self.dofs]
        vref = np.zeros(n) if reference_qvel is None else np.asarray(reference_qvel)[self.dofs].copy()
        aref = np.zeros(n) if reference_qacc is None else np.asarray(reference_qacc)[self.dofs].copy()
        if not np.isfinite(np.r_[reference_qpos, vref, aref]).all():
            raise ValueError('Finite position, velocity and acceleration references required')
        if actuator_efforts:
            # Effort-controlled joints have no prescribed trajectory acceleration.
            # In particular, preparing a hand must not feed finger-target jumps
            # into the COM task while a separate contact servo controls the fingers.
            for aid in actuator_efforts:
                indices = np.flatnonzero(self.aids == aid)
                if len(indices) != 1:
                    raise ValueError('Finite robot motor effort inside original limits required')
                i = indices[0]
                self.reference.qpos[self.qa[i]] = data.qpos[self.qa[i]]
                vref[6+i] = 0.
                aref[6+i] = 0.
        mujoco.mj_kinematics(m, self.reference); mujoco.mj_comPos(m, self.reference)
        desired = np.zeros(n)
        desired[6:] = aref[6:]+90*(reference_qpos[self.qa]-data.qpos[self.qa])+19*(vref[6:]-v[6:])
        # A positive definite objective is required by quadprog.
        size = n+24; H = np.eye(size)*1e-7; linear = np.zeros(size)
        H[:n, :n] += np.diag(self.weights)
        linear[:n] += self.weights*desired
        Jcom = np.zeros((3, m.nv)); mujoco.mj_jacSubtreeCom(m, data, Jcom, self.root)
        Jcom = Jcom[:, self.dofs]
        com_error = self.reference.subtree_com[self.root]-data.subtree_com[self.root]
        com_acc = Jcom@aref+55*com_error+15*(Jcom@(vref-v))
        Jroot = self.jacobian(data, self.root)
        Rgoal = self.reference.xmat[self.root].reshape(3, 3)
        Ractual = data.xmat[self.root].reshape(3, 3)
        angular = Jroot[3:]@aref+65*Rotation.from_matrix(Rgoal@Ractual.T).as_rotvec()+16*(Jroot[3:]@(vref-v))
        height = Jroot[2]@aref+60*(self.reference.xpos[self.root, 2]-data.xpos[self.root, 2])+16*(Jroot[2]@(vref-v))
        for J, target, weight in [(Jcom, com_acc, 1200.), (Jroot[3:], angular, 200.),
                                   (Jroot[2:3], np.array([height]), 100.)]:
            H[:n, :n] += weight*J.T@J; linear[:n] += weight*J.T@target
        Jc = []
        for geom in self.contact_geoms:
            body = int(m.geom_bodyid[geom]); point = data.geom_xpos[geom].copy()
            point[2] -= m.geom_size[geom, 0]
            Jc.append(self.jacobian(data, body, point)[:3])
        Jc = np.vstack(Jc)
        mujoco.mj_fullM(m, self.mass, data.qM)
        M = self.mass[np.ix_(self.dofs, self.dofs)]
        friction = np.zeros(m.nv)
        if self.compensate_joint_friction:
            # Friction-loss constraints are separate from qfrc_passive. Use only
            # those measured joint forces; never cancel foot or grasp contacts.
            friction = joint_friction_forces(m, data)
        h = (data.qfrc_bias-data.qfrc_passive-friction)[self.dofs]
        if measured_load is not None:
            measured_load = np.asarray(measured_load, float)
            if measured_load.shape != (m.nv,) or not np.isfinite(measured_load).all():
                raise ValueError('Finite full generalized measured load required')
            h -= measured_load[self.dofs]
        equalities = [np.column_stack([M[:6], -Jc[:, :6].T])]
        equality_targets = [-h[:6]]
        for i, body in enumerate(self.feet):
            J = self.jacobian(data, body)
            Jdot = self.jacobian(data, body, derivative=True)
            error = np.r_[self.foot_positions[i]-data.xpos[body],
                           Rotation.from_matrix(self.foot_rotations[i]@data.xmat[body].reshape(3, 3).T).as_rotvec()]
            equalities.append(np.column_stack([J, np.zeros((6, 24))]))
            equality_targets.append(100*error-20*(J@v)-Jdot@v)
        # tau = M_actuated*qdd + h_actuated - Jc_actuated.T*f
        T = np.column_stack([M[6:], -Jc[:, 6:].T])
        effort = m.actuator_forcerange[self.aids]
        if actuator_efforts:
            # A contact-hand servo can supply bounded motor efforts. The floating
            # dynamics include these efforts rather than assuming unloaded fingers.
            for aid, value in actuator_efforts.items():
                indices = np.flatnonzero(self.aids == aid)
                if (len(indices) != 1 or not np.isfinite(value) or
                        not effort[indices[0], 0] <= value <= effort[indices[0], 1]):
                    raise ValueError('Finite robot motor effort inside original limits required')
                i = indices[0]
                equalities.append(T[i:i+1])
                equality_targets.append(np.array([value-h[6+i]]))
        Aeq = np.vstack(equalities); beq = np.concatenate(equality_targets)
        G = [T, -T]; bound = [effort[:, 1]-h[6:], h[6:]-effort[:, 0]]
        for i in range(8):
            C = np.zeros((6, size)); ix = n+3*i
            C[0, ix:ix+3] = [1, 0, -.5]; C[1, ix:ix+3] = [-1, 0, -.5]
            C[2, ix:ix+3] = [0, 1, -.5]; C[3, ix:ix+3] = [0, -1, -.5]
            C[4, ix+2] = -1; C[5, ix+2] = 1
            G.append(C); bound.append(np.array([0, 0, 0, 0, 0, 500.]))
        G = np.vstack(G); bound = np.concatenate(bound)
        constraints = np.column_stack([Aeq.T, -G.T])
        rhs = np.r_[beq, -bound]
        solution = quadprog.solve_qp(H, linear, constraints, rhs, meq=len(beq))[0]
        torque = T@solution+h[6:]
        residual = float(np.max(abs(Aeq@solution-beq)))
        if residual > 1e-5 or np.max(G@solution-bound) > 1e-5:
            raise RuntimeError('QP residual exceeds declared tolerance')
        ctrl = data.ctrl.copy(); ctrl[self.aids] = torque
        return ctrl, dict(dynamics_residual=residual, planned_contact_forces=solution[n:].reshape(8, 3).tolist())
