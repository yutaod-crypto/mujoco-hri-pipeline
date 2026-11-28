"""Experimental, unpromoted observed-tilt correction for an already physically held plate."""
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from .arm_posture import ARM_JOINTS
from .floating_base import robot_bodies
from .joint_roles import fit_pose_frame


class PlateLevelCorrection:
    def __init__(self, model, side='right', maximum_deg=8., rate_rad_s=.3, proportional=.8, integral=0.):
        self.m=model; self.side=side; self.maximum=np.radians(maximum_deg)
        self.rate=rate_rad_s; self.correction=np.zeros(3)
        self.proportional=proportional; self.integral_gain=integral; self.integral=np.zeros(3)
        self.jids=np.array([model.joint(side+'_'+name+'_joint').id for name in ARM_JOINTS]+
                           [model.joint('waist_'+axis+'_joint').id for axis in ('yaw','pitch')])
        self.qa=model.jnt_qposadr[self.jids]
        self.palm=model.body(side+'_hand_C_MC').id
        self.plate=model.body('dish_returned_plate').id
        self.robot=set(robot_bodies(model)); self.floor=model.geom('floor').id
        self.scratch=mujoco.MjData(model)

    def apply(self, data, reference, object_goal, dt=.01):
        m,d=self.m,self.scratch
        actual=data.xmat[self.plate].reshape(3,3)
        yaw=np.arctan2(actual[1,0],actual[0,0])
        error=Rotation.from_matrix(Rotation.from_euler('z',yaw).as_matrix()@actual.T).as_rotvec()
        self.integral+=self.integral_gain*error*dt
        self.integral*=min(1.,self.maximum/max(np.linalg.norm(self.integral),1e-12))
        goal=self.proportional*error+self.integral; goal*=min(1.,self.maximum/max(np.linalg.norm(goal),1e-12))
        delta=goal-self.correction
        self.correction+=delta*min(1.,self.rate*dt/max(np.linalg.norm(delta),1e-12))
        d.qpos[:]=reference; mujoco.mj_kinematics(m,d)
        point=d.xpos[self.palm].copy(); rotation=d.xmat[self.palm].reshape(3,3).copy()
        seed=reference[self.qa]; widths=np.array([.25,.25,.6,.25,.25,.6,.4,.18,.12])
        low=np.maximum(m.jnt_range[self.jids,0]+.001,seed-widths)
        high=np.minimum(m.jnt_range[self.jids,1]-.001,seed+widths)
        low[2]=max(low[2],np.radians(-80)); high[2]=min(high[2],np.radians(80)); high[3]=min(high[3],.8)
        high[1]=min(high[1],-.02) if self.side=='right' else high[1]
        weights=[1,1,1,1,.067,.067,.067,1,1]
        def forward(x):
            d.qpos[:]=reference; d.qpos[self.qa]=x; mujoco.mj_kinematics(m,d)
            return d.xpos[self.palm].copy(),d.xmat[self.palm].reshape(3,3).copy()
        for scale in (1.,.5,0.):
            C=Rotation.from_rotvec(scale*self.correction).as_matrix()
            position=np.asarray(object_goal)+C@(point-object_goal)
            x,evidence=fit_pose_frame(position,C@rotation,seed,seed,low,high,forward,
                                      active_indices=range(9),posture_weights=weights,
                                      continuity_weights=weights,max_evaluations=35)
            if not evidence['kinematic_passed']: continue
            proposed=reference.copy(); proposed[self.qa]=x
            d.qpos[:]=data.qpos
            # Copy named robot coordinates; retain every observed task-object pose.
            for j in range(m.njnt):
                if m.jnt_bodyid[j] not in self.robot: continue
                qa=int(m.jnt_qposadr[j]); count=7 if m.jnt_type[j]==int(mujoco.mjtJoint.mjJNT_FREE) else 1
                d.qpos[qa:qa+count]=proposed[qa:qa+count]
            d.mocap_pos[:]=data.mocap_pos; d.mocap_quat[:]=data.mocap_quat; mujoco.mj_forward(m,d)
            bad=False
            for contact in d.contact:
                geoms=[int(contact.geom1),int(contact.geom2)]; bodies=m.geom_bodyid[geoms]
                if self.floor in geoms or self.plate in bodies or not any(b in self.robot for b in bodies): continue
                names=[m.body(int(b)).name for b in bodies]
                same=any(all(n.startswith(tuple(s+'_'+f for f in ('hand','thumb','index','middle','ring','pinky'))) for n in names) for s in ('left','right'))
                if not same and contact.dist<-.0005: bad=True; break
            if not bad:
                return proposed,dict(scale=scale,correction_deg=float(np.degrees(np.linalg.norm(scale*self.correction))),fit=evidence)
        raise ValueError('No collision-screened bounded plate-level correction')
