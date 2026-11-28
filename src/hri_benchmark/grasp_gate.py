"""A measured prerequisite for starting a receiving actor's reach.

This is a grasp-start check, not a force-closure certificate or a handover policy.
The fixture/support and motion thresholds are local simulation choices.
"""
from dataclasses import dataclass
import numpy as np
import mujoco
from scipy.spatial.transform import Rotation

@dataclass(frozen=True)
class GraspEvidence:
    time: float
    lifted: bool
    opposing_finger_contacts: bool
    externally_supported: bool
    slow: bool
    position_in_palm: tuple
    quaternion_in_palm_wxyz: tuple

class GraspStartGate:
    """Continuous evidence is required; duplicate reads cannot accumulate dwell."""
    def __init__(self, dwell=.25, max_gap=.03, position_tolerance=.006, angle_tolerance=.15):
        self.dwell=dwell;self.max_gap=max_gap;self.position_tolerance=position_tolerance;self.angle_tolerance=angle_tolerance
        self.last_time=None;self.since=None;self.anchor=None;self.confirmed_at=None
        self.currently_held=False;self.events=[]

    def update(self,e):
        if self.last_time is not None and e.time<self.last_time:raise ValueError('Grasp evidence time went backwards')
        if self.last_time==e.time:return self.confirmed_at is not None
        continuous=self.last_time is not None and e.time-self.last_time<=self.max_gap+1e-10
        self.last_time=e.time
        eligible=e.lifted and e.opposing_finger_contacts and not e.externally_supported and e.slow
        if not eligible or not continuous:self.since=None;self.anchor=None
        stable=False
        if eligible:
            if self.anchor is None:self.anchor=e;self.since=e.time
            dp=np.linalg.norm(np.array(e.position_in_palm)-self.anchor.position_in_palm)
            dq=(Rotation.from_quat(e.quaternion_in_palm_wxyz,scalar_first=True)*Rotation.from_quat(self.anchor.quaternion_in_palm_wxyz,scalar_first=True).inv()).magnitude()
            stable=dp<=self.position_tolerance and dq<=self.angle_tolerance
            if not stable:self.anchor=e;self.since=e.time
        self.currently_held=bool(eligible and stable)
        if self.confirmed_at is None and self.currently_held and e.time-self.since>=self.dwell-1e-10:
            self.confirmed_at=float(e.time);self.events.append(dict(time=float(e.time),event='object_grasp_confirmed'))
        return self.confirmed_at is not None


class PhysicalGraspMonitor:
    """Extract evidence from a named free object and actual MuJoCo contacts.

    Call on a forwarded state at its timestamp. It rejects assisted models rather
    than counting a weld or a kinematic object as a physical grasp.
    """
    def __init__(self,m,d,object_name,side='right',min_lift=.03,min_force=.05):
        self.m=m;self.object_name=object_name;self.side=side;self.min_lift=min_lift;self.min_force=min_force
        try:self.object=m.body(object_name).id
        except KeyError:raise ValueError(f'No object body named {object_name!r} in this scene') from None
        if self.object==0 or m.body_mocapid[self.object]>=0 or m.body_jntnum[self.object]!=1 or m.jnt_type[m.body_jntadr[self.object]]!=mujoco.mjtJoint.mjJNT_FREE:
            raise ValueError('Grasp target must be a free dynamic rigid body')
        if m.neq:raise ValueError('Grasp monitor requires an unassisted model without equality constraints')
        self.palm=m.body(side+'_hand_C_MC').id
        self.object_bodies={self.object}
        for i in range(self.object+1,m.nbody):
            if int(m.body_parentid[i]) in self.object_bodies:self.object_bodies.add(i)
        self.reset_z=float(d.xpos[self.object,2]);self.gate=GraspStartGate()
        for c in d.contact:
            if any(int(m.geom_bodyid[g]) in self.object_bodies for g in (c.geom1,c.geom2)) and c.dist<-.001:
                raise ValueError('Initially penetrating object reset is not valid grasp evidence')

    def evidence(self,d):
        m=self.m;fingers={};external=False
        for i,c in enumerate(d.contact):
            b1,b2=(int(m.geom_bodyid[g]) for g in (c.geom1,c.geom2))
            if (b1 in self.object_bodies)==(b2 in self.object_bodies):continue
            other=b2 if b1 in self.object_bodies else b1
            name=m.body(other).name
            finger=next((f for f in ('thumb','index','middle','ring','pinky') if name.startswith(self.side+'_'+f+'_')),None)
            force=np.zeros(6);mujoco.mj_contactForce(m,d,i,force)
            if finger is None:
                if force[0]>=self.min_force:external=True
            elif force[0]>=self.min_force:
                # Orient normals consistently from object toward contacting finger.
                normal=np.asarray(c.frame[:3])*(1 if b1 in self.object_bodies else -1)
                fingers.setdefault(finger,[]).append(normal.copy())
        opposed=any(np.dot(a,b)<-.3 for a in fingers.get('thumb',[]) for f,normals in fingers.items() if f!='thumb' for b in normals)
        rp=d.xmat[self.palm].reshape(3,3);ro=d.xmat[self.object].reshape(3,3)
        position=rp.T@(d.xpos[self.object]-d.xpos[self.palm])
        rotation=Rotation.from_matrix(rp.T@ro).as_quat(scalar_first=True)
        velocity=np.zeros(6);mujoco.mj_objectVelocity(m,d,mujoco.mjtObj.mjOBJ_BODY,self.object,velocity,0)
        return GraspEvidence(float(d.time),bool(d.xpos[self.object,2]-self.reset_z>=self.min_lift),bool(opposed),external,
                             bool(np.linalg.norm(velocity[3:])<.10 and np.linalg.norm(velocity[:3])<1.),tuple(position),tuple(rotation))

    def update(self,d):return self.gate.update(self.evidence(d))


class ReceivingClock:
    """A receiving reach cannot begin before measured, sustained grasp evidence.

    Acquisition/release is deliberately not implemented. Loss of the grasp aborts
    execution; it must not silently continue a receiving animation.
    """
    def __init__(self,monitor,reaction_time=.2):
        if not np.isfinite(reaction_time) or reaction_time<0:raise ValueError('Invalid reaction time')
        self.monitor=monitor;self.reaction_time=reaction_time

    def update(self,d):
        self.monitor.update(d)
        if self.monitor.gate.confirmed_at is not None and not self.monitor.gate.currently_held:
            raise RuntimeError('Grasp lost: stop receiving reach and invoke recovery')
        return self.sample(float(d.time))

    def sample(self,time):
        confirmed=self.monitor.gate.confirmed_at
        if confirmed is None:return 0.,'waiting_for_object_grasp'
        elapsed=float(time)-confirmed-self.reaction_time
        if elapsed<0:return 0.,'reaction_wait'
        return elapsed,('reach' if elapsed<2.8 else 'dwell' if elapsed<5 else 'withdraw' if elapsed<7.8 else 'rest')
