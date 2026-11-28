"""Bounded seven-coordinate arm retargeting for the MakeHuman source skeleton.

Shoulder (3), elbow hinge (1), forearm roll (1), wrist bend/deviation (2).
This is a kinematic engineering model, not an OpenSim biomechanical model.
Angles are defined in calibrated source-bone frames, never world Euler bounds.
"""
import numpy as np
from scipy.optimize import least_squares
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation

COORDINATES = ('shoulder_flexion', 'shoulder_abduction', 'shoulder_axial',
               'elbow_flexion', 'forearm_rotation', 'wrist_flexion', 'wrist_deviation')
LOW_DEG = np.array([-25., 5., -75., 15., -80., -35., -25.])
HIGH_DEG = np.array([100., 65., 75., 130., 80., 35., 25.])


def unit(v):
    return v / np.linalg.norm(v)


def turn(axis, angle):
    return Rotation.from_rotvec(axis * angle).as_matrix()


class AnatomicalArm:
    def __init__(self, human, side='L'):
        self.human = human
        self.side = side
        self.shoulder = human.head['upperarm01.' + side].copy()
        self.elbow = human.head['lowerarm01.' + side].copy()
        self.wrist = human.head['wrist.' + side].copy()
        upper = unit(self.elbow - self.shoulder)
        self.forearm = unit(self.wrist - self.elbow)
        self.hinge = unit(np.cross(upper, self.forearm))
        self.bind_elbow = np.arccos(np.dot(upper, self.forearm))
        source = np.column_stack((np.cross(self.hinge, upper), self.hinge, upper))
        self.base = np.column_stack(([-1, 0, 0], [0, 1, 0], [0, 0, -1])) @ source.T
        hand = unit(human.head['finger3-1.' + side] - self.wrist)
        span = human.head['finger2-1.' + side] - human.head['finger5-1.' + side]
        self.palm = unit(np.cross(hand, span)) * (1 if side == 'L' else -1)
        self.wrist_bend = unit(np.cross(hand, self.palm))
        self.sign = 1 if side == 'L' else -1
        self.low = np.deg2rad(LOW_DEG)
        self.high = np.deg2rad(HIGH_DEG)
        self.preferred = np.deg2rad([15, 10, 0, 65, 0, 0, 0])

    def validate(self, q):
        q = np.asarray(q, dtype=float)
        if q.shape != (7,) or not np.isfinite(q).all():
            raise ValueError('Human arm needs seven finite anatomical coordinates')
        if np.any(q < self.low - 1e-8) or np.any(q > self.high + 1e-8):
            raise ValueError('Human arm exceeds anatomical design limits')
        return q

    def matrices(self, q):
        flex, abduct, axial, elbow, roll, bend, deviation = self.validate(q)
        upper = Rotation.from_euler('YXZ', [flex, -self.sign * abduct, -axial]).as_matrix() @ self.base
        lower = turn(self.hinge, elbow - self.bind_elbow)
        twist = turn(self.forearm, roll)
        wrist = turn(self.wrist_bend, bend) @ turn(self.palm, deviation)
        return upper, lower, twist, wrist

    def forward(self, q):
        upper, lower, twist, wrist = self.matrices(q)
        ep = self.shoulder + upper @ (self.elbow - self.shoulder)
        wp = ep + upper @ lower @ (self.wrist - self.elbow)
        yaw = Rotation.from_euler('z', self.human.body_yaw).as_matrix()
        origin = self.human.origin
        return origin + yaw @ (wp - origin), yaw @ upper @ lower @ twist @ wrist

    def angles(self, q):
        matrices = self.matrices(q)
        return {name + '.' + self.side: Rotation.from_matrix(matrix).as_euler('xyz')
                for name, matrix in zip(('upperarm01', 'lowerarm01', 'lowerarm02', 'wrist'), matrices)}

    def solve(self, position, orientation, seed=None):
        seed = self.preferred if seed is None else self.validate(seed)
        position, orientation = np.asarray(position), np.asarray(orientation)
        def residual(q):
            p, r = self.forward(q)
            return np.r_[100 * (p - position),
                         10 * Rotation.from_matrix(r @ orientation.T).as_rotvec(),
                         .002 * (q - seed)]
        result = least_squares(residual, np.clip(seed, self.low + 1e-9, self.high - 1e-9),
                               bounds=(self.low, self.high), max_nfev=100,
                               xtol=1e-10, ftol=1e-10, gtol=1e-10)
        error = residual(result.x)[:6]
        if np.linalg.norm(error[:3]) / 100 > .0001 or np.linalg.norm(error[3:]) / 10 > np.deg2rad(.05):
            raise ValueError(f'Human arm pose is infeasible within limits: {error.tolist()}')
        return self.validate(result.x)


def prepare_receiver(human):
    h = human
    h.arm_model = AnatomicalArm(h)
    h.other_arm_model = AnatomicalArm(h, 'R')
    h.rest_q = np.deg2rad(h.spec.get('rest_arm_degrees', [0, 5, 0, 25, 0, 0, 0]))
    h.left_q = np.deg2rad(h.spec.get('idle_arm_degrees', [-15, 5, 0, 20, 0, 0, 0]))
    h.arm_model.validate(h.rest_q)
    h.other_arm_model.validate(h.left_q)
    h.goal_R = Rotation.from_quat(h.spec['fork_quaternion'], scalar_first=True).as_matrix()
    desired = h.goal_R @ np.array(h.fit['wrist_rotation'])
    h.wrist_position = np.asarray(h.spec['wrist_goal'])
    h.arm_q = h.arm_model.solve(h.wrist_position, desired)
    h.fork_position = h.wrist_position + h.goal_R @ (np.asarray(h.fit['fork_origin']) - h.fit['wrist_position'])
    h.arm_q = h.arm_model.solve(h.wrist_position + h.goal_R @ np.asarray(h.spec['ready_wrist_offset_local']), desired, h.arm_q)
    # Kept as a zero-valued legacy serialization field; wrist lives inside arm_q.
    h.wrist_angles = np.zeros(3)
    h.ready_angles = h.angles(h.open, 1.)


def move_receiver(h, position, orientation, time, duration, arch=0.):
    """Continuous Cartesian alignment, solved with joint bounds at every waypoint."""
    # All calls start at an actually commanded arm state, including interrupted moves.
    current = receiver_coordinates(h, time)
    start, start_rotation = h.arm_model.forward(current)
    turn_vector = Rotation.from_matrix(orientation @ start_rotation.T).as_rotvec()
    qs = [current.copy()]
    for u in np.linspace(0, 1, 41)[1:]:
        point=start+(position-start)*u+np.array([0.,0.,4*float(arch)*u*(1-u)])
        q = h.arm_model.solve(point,
                             Rotation.from_rotvec(turn_vector * u).as_matrix() @ start_rotation, qs[-1])
        qs.append(q)
    # Total joint travel does not bound peak speed on a curved IK path.
    # Shape-preserving cubic interpolation stays inside each waypoint interval;
    # retime its actual derivatives after applying the quintic clock.
    spline=PchipInterpolator(np.linspace(0,1,len(qs)),np.asarray(qs),axis=0)
    phase=np.linspace(0,1,2001);blend=phase**3*(10-15*phase+6*phase*phase)
    rate=30*phase**2*(1-phase)**2;acceleration=60*phase*(1-phase)*(1-2*phase)
    slope=spline.derivative()(blend)
    velocity=slope*rate[:,None]
    accel=spline.derivative(2)(blend)*rate[:,None]**2+slope*acceleration[:,None]
    wrist_slope=np.asarray(position)-start+np.outer(4*float(arch)*(1-2*blend),[0.,0.,1.])
    wrist_peak=np.max(np.linalg.norm(wrist_slope*rate[:,None],axis=1))
    duration=max(float(duration),float(np.max(abs(velocity))/1.25),
                 float(np.sqrt(np.max(abs(accel))/8.)),float(wrist_peak/.55))
    h.arm_before = current
    h.arm_q = qs[-1]
    h.wrist_before = np.zeros(3)
    h.wrist_angles = np.zeros(3)
    h.align_time = float(time)
    h.alignment_duration = duration
    h.alignment_path = dict(interpolation='pchip',arm=np.asarray(qs).tolist(), wrist=np.zeros((len(qs), 3)).tolist())
    h._alignment_spline_path=h.alignment_path;h._alignment_spline=spline


def receiver_coordinates(h, time):
    if h.align_time is None:
        return h.arm_q.copy()
    u = np.clip((time - h.align_time) / h.alignment_duration, 0, 1)
    if h.alignment_path is not None and h.alignment_path.get('kind')=='velocity_tracking':
        path=h.alignment_path;q0,q1=np.asarray(path['arm']);v0=np.asarray(path['velocity_before']);v1=np.asarray(path['velocity_after']);dt=h.alignment_duration
        return (2*u**3-3*u*u+1)*q0+(-2*u**3+3*u*u)*q1+(u**3-2*u*u+u)*dt*v0+(u**3-u*u)*dt*v1
    u = u**3 * (10 - 15 * u + 6 * u*u)
    if h.alignment_path is not None:
        values = np.asarray(h.alignment_path['arm'])
        if h.alignment_path.get('interpolation')=='pchip':
            if getattr(h,'_alignment_spline_path',None) is not h.alignment_path:
                h._alignment_spline=PchipInterpolator(np.linspace(0,1,len(values)),values,axis=0)
                h._alignment_spline_path=h.alignment_path
            return h._alignment_spline(u)
        return np.array([np.interp(u, np.linspace(0, 1, len(values)), values[:, j]) for j in range(7)])
    return h.arm_before + u * (h.arm_q - h.arm_before)


def track_receiver(h, position, orientation, time, dt=.02):
    """Contact-phase tracking with continuous velocity and bounded acceleration."""
    current=receiver_coordinates(h,time)
    target=h.arm_model.solve(position,orientation,current)
    previous=getattr(h,'tracking_velocity',np.zeros(7))
    desired=np.clip(6*(target-current),-.8,.8)
    velocity=previous+np.clip(desired-previous,-3.*dt,3.*dt)
    proposed=current+.5*(previous+velocity)*dt
    if np.any(proposed<h.arm_model.low) or np.any(proposed>h.arm_model.high):
        raise ValueError('Human tracking would exceed joint limits')
    h.arm_before=current;h.arm_q=proposed;h.wrist_before=np.zeros(3);h.wrist_angles=np.zeros(3)
    h.align_time=float(time);h.alignment_duration=dt
    h.alignment_path=dict(kind='velocity_tracking',arm=[current.tolist(),proposed.tolist()],
                          wrist=[[0.,0.,0.],[0.,0.,0.]],velocity_before=previous.tolist(),velocity_after=velocity.tolist())
    h.tracking_velocity=velocity
