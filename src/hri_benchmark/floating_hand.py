"""Experimental W01 motor servo for the free-base plate adapter.

Use the original hand's position-servo gains, original effort caps and firmware
limits. Update at every physics step. Contact preload is a bounded motor torque,
never an attachment, object force or simulator-state correction.
"""
import mujoco
import numpy as np

from .floating_base import joint_friction_forces
from .hand_control import W01Controller


class FloatingHandServo:
    def __init__(self, model, calibration_model, side, *, compensate_joint_friction=True):
        self.m = model
        self.compensate_joint_friction = bool(compensate_joint_friction)
        self.hand = W01Controller(model, side)
        self.aids = self.hand.aids
        self.dofs = model.jnt_dofadr[self.hand.jids]
        original = np.array([calibration_model.actuator(model.actuator(int(a)).name).id
                             for a in self.aids])
        self.kp = calibration_model.actuator_gainprm[original, 0].copy()
        self.kd = -calibration_model.actuator_biasprm[original, 2].copy()
        if (np.any(self.kp <= 0) or np.any(self.kd <= 0) or
                not np.array_equal(model.actuator_forcerange[self.aids],
                                   calibration_model.actuator_forcerange[original])):
            raise ValueError('Original positive servo gains and identical effort caps required')

    def efforts(self, data, target, *, normal_directions=None, loads=(0., 0., 0.),
                friction=None, contact_forces=None, contact_points=None):
        target = self.hand.clip(target, data.qpos[self.hand.qa])
        loads = np.asarray(loads, float)
        if loads.shape != (3,) or not np.isfinite(loads).all() or np.any(loads < 0) or np.any(loads > 8):
            raise ValueError('Three finger preload magnitudes between zero and 8 N required')
        torque = self.kp*(target-data.qpos[self.hand.qa])-self.kd*data.qvel[self.dofs]
        # Contact reaction is retained. A loaded hand can retain the vendor's
        # original joint stiction instead of actively cancelling it at equilibrium.
        if not self.compensate_joint_friction:
            friction = np.zeros(self.m.nv)
        elif friction is None:
            friction = joint_friction_forces(self.m, data)
        torque += (data.qfrc_bias-data.qfrc_passive-friction)[self.dofs]
        if contact_forces is not None:
            forces=np.asarray(contact_forces,float);points=np.asarray(contact_points,float)
            if (forces.shape!=(3,3) or points.shape!=(3,3) or
                    not np.isfinite(np.r_[forces.ravel(),points.ravel()]).all() or
                    np.max(np.linalg.norm(forces,axis=1))>12. or np.any(loads)):
                raise ValueError('Three finite bounded contact forces/points, without duplicate preload, required')
            for finger,point,force in zip(('thumb','index','middle'),points,forces):
                ids=self.hand.finger_ids[finger]
                body=self.m.body(self.hand.side+'_'+finger+'_DP').id
                jp=np.zeros((3,self.m.nv));jr=np.zeros_like(jp)
                mujoco.mj_jac(self.m,data,jp,jr,point,body)
                torque[ids]+=jp[:,self.dofs[ids]].T@force
        elif np.any(loads):
            normals = np.asarray(normal_directions, float)
            if (normals.shape != (3, 3) or not np.isfinite(normals).all() or
                    not np.allclose(np.linalg.norm(normals, axis=1), 1., atol=.002)):
                raise ValueError('Three finite unit outward surface normals required')
            for finger, normal, load in zip(('thumb', 'index', 'middle'), normals, loads):
                ids = self.hand.finger_ids[finger]
                geom = self.m.geom(self.hand.side+'_'+finger+'_elastomer').id
                jp = np.zeros((3, self.m.nv)); jr = np.zeros_like(jp)
                mujoco.mj_jac(self.m, data, jp, jr, data.geom_xpos[geom],
                              int(self.m.geom_bodyid[geom]))
                torque[ids] += jp[:, self.dofs[ids]].T@(-normal*load)
        limits = self.m.actuator_forcerange[self.aids]
        return np.clip(torque, limits[:, 0], limits[:, 1])
