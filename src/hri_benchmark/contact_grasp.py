"""Experimental measured three-finger contact allocation; motor torques provide every force."""
import mujoco
import numpy as np
from .grasp_wrench import required_normal_load


def contact_centroids(model, data, side='right', object_name='dish_returned_plate'):
    body=model.body(object_name).id; points=[];normals=[];forces=[];loads=[]
    for finger in ('thumb','index','middle'):
        entries=[]
        for ci,c in enumerate(data.contact):
            ids=[int(c.geom1),int(c.geom2)];bodies=model.geom_bodyid[ids]
            if body not in bodies:continue
            other=1 if bodies[0]==body else 0
            if not model.body(int(bodies[other])).name.startswith(side+'_'+finger+'_'):continue
            wrench=np.zeros(6);mujoco.mj_contactForce(model,data,ci,wrench)
            if wrench[0]<=0:continue
            sign=1 if other==0 else -1;frame=c.frame.reshape(3,3).T
            entries.append((c.pos.copy(),-sign*frame[:,0],float(wrench[0]),sign*frame@wrench[:3]))
        load=sum(x[2] for x in entries)
        if load<.1:raise ValueError('Three measured finger contacts required')
        normal=sum(x[1]*x[2] for x in entries)/load
        points.append(sum(x[0]*x[2] for x in entries)/load)
        normals.append(normal/np.linalg.norm(normal));loads.append(load)
        forces.append(sum(x[3] for x in entries))
    return np.array(points),np.array(normals),np.array(forces),np.array(loads)


class ContactGraspAllocation:
    def __init__(self, model, side='right'):
        self.m=model;self.side=side;self.force=None;self.last_solution=None

    def update(self, data, dt=.01):
        points,normals,measured,loads=contact_centroids(self.m,data,self.side)
        body=self.m.body('dish_returned_plate').id
        minimum=required_normal_load(points,normals,data.xipos[body],float(self.m.body_mass[body]),friction=.4)
        if not minimum['feasible']:raise ValueError('Measured grasp cannot balance the payload wrench')
        reserve=required_normal_load(points,normals,data.xipos[body],1.25*float(self.m.body_mass[body]),
            friction=.4,maximum_normal_n=np.full(3,8.))
        if not reserve['feasible']:raise ValueError('Grasp needs more than the bounded 8 N/contact allocation')
        # Capacity is checked with a 25% heavier payload. Scaling every contact's
        # minimum at the original weight incorrectly demands an internal squeeze
        # wrench that this rim grasp need not support. Command the actual weight.
        target=np.array(minimum['contact_force_world_n'])
        # Low-gain measured force feedback; smooth actuator-space loading.
        target+=.25*(target-measured)
        if self.force is None:self.force=measured.copy()
        self.force+=min(1.,dt/.08)*(target-self.force)
        magnitudes=np.linalg.norm(self.force,axis=1)
        self.force*=np.minimum(1.,12./np.maximum(magnitudes,1e-12))[:,None]
        self.last_solution=dict(required=minimum,allocation=minimum,capacity=reserve,measured_normal_n=loads.tolist())
        return points,self.force.copy(),self.last_solution
