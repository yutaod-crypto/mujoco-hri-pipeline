"""Solver contact loads on named human surfaces, in N, N m, N s and seconds.

These are forces against a kinematic collision model, not tissue or injury estimates.
"""
import numpy as np
import mujoco
from scipy.spatial.transform import Rotation

class HumanContactMeter:
    def __init__(self, model):
        self.model=model;self.regions={};self.previous=None;self.samples=0
        self._body_names=[model.body(int(b)).name or "world" for b in model.geom_bodyid]
        self._human_geoms=np.array([n.startswith("human_") for n in self._body_names])
        self.total_normal_impulse_ns=0.;self.peak_total_normal_force_n=0.;self.active_duration_s=0.

    def update(self,data,dt,time):
        m=self.model;records=[];total=0.;active_regions={}
        for i,c in enumerate(data.contact):
            ids=[int(c.geom1),int(c.geom2)]
            human=[bool(self._human_geoms[g]) for g in ids]
            if sum(human)!=1:continue
            names=[self._body_names[g] for g in ids]
            k=human.index(True);j=1-k;w=np.zeros(6);mujoco.mj_contactForce(m,data,i,w)
            normal=max(0.,float(w[0]))
            if normal<=0:continue
            from .observations import category, mocap_driven
            other=category(names[j] if m.geom_bodyid[ids[j]] else (m.geom(ids[j]).name or 'world'))
            frame=c.frame.reshape(3,3);sign=1 if k==1 else -1
            force=sign*(frame.T@w[:3]);torque=sign*(frame.T@w[3:])
            velocities=[]
            for g in ids:
                vel=np.zeros(6);mujoco.mj_objectVelocity(m,data,mujoco.mjtObj.mjOBJ_GEOM,g,vel,0)
                if mocap_driven(m,int(m.geom_bodyid[g])) and self.previous is not None:
                    old_t,old_pos,old_rot=self.previous;elapsed=time-old_t
                    if elapsed>0:
                        vel[3:]=(data.geom_xpos[g]-old_pos[g])/elapsed
                        vel[:3]=Rotation.from_matrix(data.geom_xmat[g].reshape(3,3)@old_rot[g].reshape(3,3).T).as_rotvec()/elapsed
                velocities.append(vel[3:]+np.cross(vel[:3],c.pos-data.geom_xpos[g]))
            closing=max(0.,-float(np.dot(velocities[k]-velocities[j],sign*frame[0])))
            key=names[k]+'|'+other
            total+=normal;active_regions[key]=active_regions.get(key,0.)+normal
            records.append(dict(human_body=names[k],other_body=names[j],other_category=other,geom_ids=ids,
                position_world=c.pos.tolist(),normal_force_n=normal,tangential_force_n=float(np.linalg.norm(w[1:3])),
                resultant_force_n=float(np.linalg.norm(force)),force_on_human_world_n=force.tolist(),
                torque_on_human_world_nm=torque.tolist(),normal_impulse_ns=normal*dt,
                penetration_m=max(0.,-float(c.dist)),closing_speed_m_s=closing))
            region=self.regions.setdefault(key,dict(peak_contact_force_n=0.,peak_total_normal_force_n=0.,normal_impulse_ns=0.,active_duration_s=0.,peak_closing_speed_m_s=0.,maximum_penetration_m=0.))
            region['peak_contact_force_n']=max(region['peak_contact_force_n'],float(np.linalg.norm(force)))
            region['peak_closing_speed_m_s']=max(region['peak_closing_speed_m_s'],closing)
            region['maximum_penetration_m']=max(region['maximum_penetration_m'],max(0.,-float(c.dist)))
        for key,normal in active_regions.items():
            region=self.regions[key];region['normal_impulse_ns']+=normal*dt;region['active_duration_s']+=dt
            region['peak_total_normal_force_n']=max(region['peak_total_normal_force_n'],normal)
        self.total_normal_impulse_ns+=total*dt;self.peak_total_normal_force_n=max(self.peak_total_normal_force_n,total)
        if total>0:self.active_duration_s+=dt
        self.previous=(float(time),data.geom_xpos.copy(),data.geom_xmat.copy());self.samples+=1
        return dict(contact_state_time=float(time),total_normal_force_n=total,contacts=records)

    def summary(self):
        return dict(samples=self.samples,total_normal_impulse_ns=self.total_normal_impulse_ns,
            peak_total_normal_force_n=self.peak_total_normal_force_n,active_duration_s=self.active_duration_s,
            regions=self.regions,interpretation='MuJoCo solver loads on a kinematic human; no tissue pressure or injury calibration')
