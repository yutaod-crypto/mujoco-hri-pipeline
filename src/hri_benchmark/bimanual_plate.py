"""Event-gated two-arm plate control. No task-object state writes or attachments.

A geometry plan is only a proposal. Physical success is independently evaluated.
"""
from copy import deepcopy
import numpy as np
import mujoco
from scipy.spatial.transform import Rotation as R, Slerp
from .dining_scene import smooth
from .workspace_occupancy import ClearanceGate


def interpolate_pose(start, target, fraction):
    """Clamp polynomial roundoff at the Slerp boundary, including exact arrival."""
    u=float(np.clip(fraction,0.,1.))
    rotation=Slerp([0,1],R.from_quat([start['quaternion_wxyz'],target['quaternion_wxyz']],scalar_first=True))([u])[0]
    delta=rotation*R.from_quat(start['quaternion_wxyz'],scalar_first=True).inv()
    return dict(position=((1-u)*np.array(start['position'])+u*np.array(target['position'])).tolist(),quaternion_wxyz=rotation.as_quat(scalar_first=True).tolist(),normals=delta.apply(start['normals']).tolist())


def bilateral_support(measurement, side, minimum_force=.10):
    forces=measurement['hands'][side]['finger_force_n']
    return forces['thumb']>=minimum_force and sum(forces[f] for f in ('index','middle','ring','pinky'))>=2*minimum_force


def receiver_support_ready(measurement, mass_kg=.1):
    """Evidence for starting gradual release; subsequent retention remains required."""
    return (bilateral_support(measurement, 'left') and
            bilateral_support(measurement, 'right') and
            measurement['hands']['right']['upward_force_n'] >= .4*mass_kg*9.81 and
            not measurement['support_geoms'] and measurement['tilt_deg'] < 12)


class SustainedEvidence:
    def __init__(self, duration=.15):
        self.duration=duration;self.since=None;self.last=None

    def update(self, condition, now):
        if not condition or self.last is None or not 0<now-self.last<=.021:
            self.since=None
        if condition and self.since is None:self.since=now
        self.last=now
        return condition and now-self.since>=self.duration-1e-9


class PlateSequence:
    """Only current occupancy/contact/pose observations admit each transition.

    Time parameterizes a motion primitive; it never proves object ownership.
    A failed gate holds the current commands and terminates the trial on timeout.
    This is not a certified emergency stop or human collision recovery policy.
    """
    def __init__(self, plan, scope='transfer', effort=(6.,4.,4.)):
        if scope not in ('pickup','transfer'):raise ValueError('Unknown component scope')
        self.plan=deepcopy(plan);self.scope=scope;self.effort=effort
        self.nodes=plan['nodes'][1:]
        if scope=='pickup':self.nodes=self.nodes[:next(i+1 for i,n in enumerate(self.nodes) if n[0]=='left_lift')]
        self.index=-1;self.phase='wait_clear';self.started=None;self.events=[];self.failed=None;self.done=False
        self.gate=ClearanceGate();self.evidence=SustainedEvidence()
        self.poses=deepcopy(plan['initial']);self.from_poses=None
        self.hand_blend={'left':0.,'right':0.};self.object_position=np.array(plan['initial_object']);self.object_yaw=0.
        self.current_object_start=self.object_position.copy();self.current_yaw_start=0.
        self.closed=np.array(plan['closed']);self.open=np.array(plan['open'])

    def _advance(self, now):
        self.index+=1;self.evidence=SustainedEvidence();self.started=now
        if self.index==len(self.nodes):self.done=True;self.phase='done';self.events.append(dict(time_s=now,event='component_controller_finished'));return
        self.phase=self.nodes[self.index][0];self.from_poses=deepcopy(self.poses)
        self.current_object_start=self.object_position.copy();self.current_yaw_start=self.object_yaw
        self.events.append(dict(time_s=now,event=self.phase))

    def _object_grasp(self, side, point, object_yaw):
        c=self.plan['grasp_candidate'];mirror=np.diag([1,-1,1]) if side=='right' else np.eye(3)
        yaw=(225 if side=='right' else 45)+object_yaw;z=R.from_euler('z',yaw,degrees=True).as_matrix()
        rotation=z@mirror@R.from_quat(c['quaternion_wxyz'],scalar_first=True).as_matrix()@mirror
        return dict(position=(point+z@mirror@(np.array(c['palm'])-c['origin'])).tolist(),quaternion_wxyz=R.from_matrix(rotation).as_quat(scalar_first=True).tolist(),normals=(np.array(c['normals'])@(z@mirror).T).tolist())

    def command(self, env, measurement, access):
        now=float(env.data.time)
        if self.index<0:
            permission=self.gate.update(access,now)
            if permission['allowed']:self._advance(now)
        elif not self.done and not self.failed:
            name,duration,targets,closing,objgoal=self.nodes[self.index];u=float(np.clip(smooth((now-self.started)/duration),0.,1.))
            for side,target in targets.items():
                self.poses[side]=interpolate_pose(self.from_poses[side],target,u)
            if objgoal is not None:
                self.object_position=(1-u)*self.current_object_start+u*np.array(objgoal['position']);self.object_yaw=(1-u)*self.current_yaw_start+u*objgoal['yaw']
                for side in targets:self.poses[side]=self._object_grasp(side,self.object_position,self.object_yaw)
            if closing:self.hand_blend[closing]=u
            if name in ('left_release','right_release'):self.hand_blend[name.split('_')[0]]=1-u
            pose_ready=all(np.linalg.norm(env.data.xpos[env.arm[s]['body']]-pose['position'])<.006 and (R.from_quat(env.data.xquat[env.arm[s]['body']],scalar_first=True).inv()*R.from_quat(pose['quaternion_wxyz'],scalar_first=True)).magnitude()<.06 for s,pose in self.poses.items())
            condition=u>=1 and pose_ready
            if name=='left_close':condition=condition and bilateral_support(measurement,'left')
            if name in ('left_lift','left_carry'):
                condition=condition and bilateral_support(measurement,'left') and measurement['lift_m']>=.08 and not measurement['support_geoms'] and measurement['tilt_deg']<12
            if name=='right_close':
                condition=condition and receiver_support_ready(measurement)
            if name in ('left_release','left_clear','right_carry'):
                condition=condition and bilateral_support(measurement,'right') and measurement['lift_m']>=.08 and measurement['tilt_deg']<12
            if name=='left_clear':condition=condition and sum(measurement['hands']['left']['finger_force_n'].values())<.02
            if name=='right_lower_cart':condition=condition and 'fixture_cart_top' in measurement['support_geoms'] and measurement['linear_speed_m_s']<.03
            if name in ('right_release','right_clear'):
                condition=condition and 'fixture_cart_top' in measurement['support_geoms'] and measurement['linear_speed_m_s']<.03
                if name=='right_clear':condition=condition and sum(measurement['hands']['right']['finger_force_n'].values())<.02
            if self.evidence.update(condition,now):self._advance(now)
            elif now-self.started>duration+3.:
                self.failed='transition_evidence_timeout:'+name;self.events.append(dict(time_s=now,event=self.failed))
            # Re-entry into the actual proposed pickup envelope invalidates entry.
            if name in ('left_lower','left_insert','left_close') and access['occupied']:
                self.failed='human_reentry_during_pickup';self.events.append(dict(time_s=now,event=self.failed))
        commands={}
        for side,pose in self.poses.items():
            h=env.hand[side];blend=self.hand_blend[side];q=self.open+(self.closed-self.open)*blend;m,d=env.model,env.data
            for k,finger in enumerate(('thumb','index','middle')):
                ids=h.finger_ids[finger];g=m.geom(side+'_'+finger+'_elastomer').id
                jp=np.zeros((3,m.nv));jr=np.zeros_like(jp);mujoco.mj_jac(m,d,jp,jr,d.geom_xpos[g],int(m.geom_bodyid[g]))
                force=-np.array(pose['normals'][k])*self.effort[k]*blend
                q[ids]+=jp[:,m.jnt_dofadr[h.jids[ids]]].T@force/m.actuator_gainprm[h.aids[ids],0]
            commands[side]=dict(position=pose['position'],quaternion_wxyz=pose['quaternion_wxyz'],hand=q.tolist(),contact_guard=False)
        return commands


def measure(env):
    m,d=env.model,env.data;b=m.body('dish_returned_plate').id
    hands={s:dict(finger_force_n={f:0. for f in ('thumb','index','middle','ring','pinky')},upward_force_n=0.) for s in ('left','right')}
    supports={};contacts=[];forbidden=[];protected=[]
    for i,c in enumerate(d.contact):
        ids=[int(c.geom1),int(c.geom2)];bids=m.geom_bodyid[ids];cats=[env.geom_categories[g] for g in ids]
        if b not in bids and 'robot' not in cats:continue
        names=[env.contact_geom_names[g] for g in ids];bodies=[env.contact_body_names[g] for g in ids]
        w=np.zeros(6);mujoco.mj_contactForce(m,d,i,w)
        if b in bids and w[0]>0:
            which=list(bids).index(b);other=1-which;name=bodies[other];world=np.array(c.frame).reshape(3,3).T@w[:3]*(1 if which==1 else -1)
            contacts.append(dict(other_body=name,other_geom=names[other],force_on_plate_world_n=world.tolist(),normal_force_n=float(w[0]),position_world=c.pos.tolist()))
            if cats[other]=='fixture':supports[names[other]]=supports.get(names[other],0.)+float(w[0])
            for side in hands:
                if name.startswith(side+'_'):
                    hands[side]['upward_force_n']+=float(world[2])
                    for finger in hands[side]['finger_force_n']:
                        if name.startswith(side+'_'+finger+'_'):hands[side]['finger_force_n'][finger]+=float(w[0])
        cross_hands=cats==['robot','robot'] and any(n.startswith('left_') for n in bodies) and any(n.startswith('right_') for n in bodies)
        plate_hit=b in bids and ('human' in cats or any(n.startswith(('dish_active_','dish_later_plate','dish_returned_cup','utensil_')) for n in bodies))
        torso_hit='torso_link' in bodies and any(n.startswith(('left_','right_')) for n in bodies)
        if torso_hit or plate_hit or ('robot' in cats and ('human' in cats or ('fixture'in cats and 'floor'not in names) or any(n.startswith(('utensil_','dish_active_','dish_later_plate','dish_returned_cup')) for n in bodies))) or cross_hands:
            if w[0]>.01 or c.dist<-.0005:forbidden.append(dict(geoms=names,bodies=bodies,normal_force_n=float(w[0]),penetration_m=max(0.,-float(c.dist))))
    v=np.zeros(6);mujoco.mj_objectVelocity(m,d,mujoco.mjtObj.mjOBJ_BODY,b,v,0)
    for name,initial in env.initial_dishes.items():
        if name!='dish_returned_plate':protected.append(np.linalg.norm(d.xpos[m.body(name).id]-initial))
    return dict(time_s=float(d.time),position=d.xpos[b].tolist(),quaternion_wxyz=d.xquat[b].tolist(),lift_m=float(d.xpos[b,2]-env.initial_dishes['dish_returned_plate'][2]),tilt_deg=float(np.degrees(np.arccos(np.clip(d.xmat[b].reshape(3,3)[2,2],-1,1)))),linear_speed_m_s=float(np.linalg.norm(v[3:])),hands=hands,support_geoms=[g for g,f in supports.items() if f>.01],contacts=contacts,forbidden_contacts=forbidden,protected_displacement_m=float(max(protected,default=0.)))

class JointPlateSequence:
    """Follow a screened joint path, with measured grasp/load/support gates.

    The waist and fingers remain position-actuated. Object poses are observations;
    this policy never changes body poses, constraints, friction or external forces.
    """
    def __init__(self, plan, effort=(6.,4.,4.)):
        self.plan=deepcopy(plan);self.effort=effort;self.index=-1;self.phase='wait_clear';self.started=None
        self.events=[];self.failed=None;self.done=False;self.gate=ClearanceGate();self.evidence=SustainedEvidence()
        self.paths={p['name']:[r for r in plan['path'] if r['phase']==p['name']] for p in plan['phases']}
        self.cart_descent=0.;self.blend={'left':0.,'right':0.};self.q={s:np.array(q) for s,q in plan['reset_arm'].items()};self.waist=0.
        self.object_goal=np.array(plan['base_plan']['initial_object']);self.last_targets={s:q.copy() for s,q in self.q.items()};self.bearings={'left':45.,'right':plan['receiver_bearing']};self.base=plan['base_plan'];self.hands={s:np.array(self.base['open']) for s in self.q}

    def _advance(self, now):
        self.index+=1;self.evidence=SustainedEvidence();self.started=now
        if self.index==len(self.plan['phases']):self.done=True;self.phase='done';self.events.append(dict(time_s=now,event='component_controller_finished'));return
        self.phase=self.plan['phases'][self.index]['name'];self.events.append(dict(time_s=now,event=self.phase))

    def command(self, env, measurement, access):
        now=float(env.data.time)
        if self.index<0:
            if self.gate.update(access,now)['allowed']:self._advance(now)
        elif not self.done and not self.failed:
            phase=self.plan['phases'][self.index];name=phase['name'];duration=phase['duration'];fraction=float(np.clip((now-self.started)/duration,0,1))
            # The archived pickup prefix already contains quintic interpolation.
            u=fraction if name in ('left_lower','left_insert','left_close','left_lift') else float(smooth(fraction))
            rows=self.paths[name];grid=np.array([r['u'] for r in rows]);j=min(max(np.searchsorted(grid,u,side='right')-1,0),len(rows)-2);a,b=rows[j:j+2];v=float(np.clip((u-a['u'])/(b['u']-a['u']),0,1))
            for s in self.q:
                self.q[s]=(1-v)*np.array(a['arms'][s])+v*np.array(b['arms'][s]);self.hands[s]=(1-v)*np.array(a['hands'][s])+v*np.array(b['hands'][s]);self.bearings[s]=(1-v)*a['bearings'][s]+v*b['bearings'][s]
            self.waist=(1-v)*a['waist_yaw_rad']+v*b['waist_yaw_rad'];self.object_goal=(1-v)*np.array(a['object_position'])+v*np.array(b['object_position'])
            if name in ('left_close','right_close'):self.blend[name.split('_')[0]]=float(smooth(fraction))
            if name in ('left_release','right_release'):self.blend[name.split('_')[0]]=1-float(smooth(fraction))
            pose_ready=all(np.max(abs(env.data.qpos[env.arm[s]['qa']]-q))<.025 for s,q in self.last_targets.items()) and abs(env.data.qpos[env.model.joint('waist_yaw_joint').qposadr[0]]-self.waist)<.015
            condition=fraction>=1 and pose_ready
            if name=='left_close':condition=condition and bilateral_support(measurement,'left')
            if name in ('left_lift','left_carry'):condition=condition and bilateral_support(measurement,'left') and measurement['lift_m']>=.08 and not measurement['support_geoms'] and measurement['tilt_deg']<12
            if name=='right_close':condition=condition and receiver_support_ready(measurement)
            if name in ('left_release','left_clear','left_park','turn_to_cart','right_carry'):condition=condition and bilateral_support(measurement,'right') and measurement['lift_m']>=.08 and measurement['tilt_deg']<12 and not measurement['support_geoms']
            if name=='left_clear':condition=condition and sum(measurement['hands']['left']['finger_force_n'].values())<.02
            if name in ('right_lower_cart','right_release','right_clear'):
                condition=condition and 'fixture_cart_top' in measurement['support_geoms'] and measurement['linear_speed_m_s']<.03
                if name=='right_clear':condition=condition and sum(measurement['hands']['right']['finger_force_n'].values())<.02
            if self.evidence.update(condition,now):self._advance(now)
            elif now-self.started>duration+3.:self.failed='transition_evidence_timeout:'+name;self.events.append(dict(time_s=now,event=self.failed))
            if name in ('left_lower','left_insert','left_close') and access['occupied']:self.failed='human_reentry_during_pickup'
        # Once the donor has withdrawn, any renewed load invalidates ownership.
        if self.phase in ('left_park','turn_to_cart','right_carry','right_lower_cart','right_release','right_clear') and sum(measurement['hands']['left']['finger_force_n'].values())>.02:
            self.failed='donor_recontact_after_release'
        # Millimetre-scale contact search compensates the loaded grasp bias.
        # Advance only while the actual hand remains clear of the cart surface.
        if self.phase=='right_lower_cart' and now-self.started>=self.plan['phases'][self.index]['duration'] and 'fixture_cart_top' not in measurement['support_geoms']:
            from .convex_clearance import ConvexClearance
            if not hasattr(self,'cart_clearance'):
                self.cart_clearance=ConvexClearance(env.model)
                self.right_collision_geoms=[g for g in range(env.model.ngeom) if env.model.geom_contype[g] and env.contact_body_names[g].startswith('right_')]
            cart=env.model.geom('fixture_cart_top').id
            gap=min(self.cart_clearance.distance(env.data,g,cart,.02) for g in self.right_collision_geoms)
            if gap>.002:self.cart_descent=min(.004,self.cart_descent+.00006)
        commands={'waist_yaw_rad':float(self.waist)}
        qtargets={s:q.copy() for s,q in self.q.items()}
        plate_rotation=R.from_quat(measurement['quaternion_wxyz'],scalar_first=True).as_matrix()
        plate_yaw=np.arctan2(plate_rotation[1,0],plate_rotation[0,0])
        flat=R.from_euler('z',plate_yaw).as_matrix();tilt=plate_rotation@flat.T
        # Bounded observed-pose correction; all motion remains actuator-driven.
        # It compensates load-dependent tipping without relaxing the 12 degree gate.
        active=[]
        if self.phase in ('left_lift','left_carry','right_insert','right_close','left_release'):active.append('left')
        if self.phase in ('left_clear','left_park','turn_to_cart','right_carry'):active.append('right')
        if measurement['lift_m']>.025 and active:
            sd=env.ikdata;sd.qpos[:]=env.data.qpos
            for side,q in self.q.items():sd.qpos[env.arm[side]['qa']]=q
            sd.qpos[env.model.joint('waist_yaw_joint').qposadr[0]]=self.waist;mujoco.mj_kinematics(env.model,sd)
            nominal={side:(sd.xpos[env.arm[side]['body']].copy(),sd.xmat[env.arm[side]['body']].reshape(3,3).copy()) for side in active}
            error=R.from_matrix(flat@plate_rotation.T).as_rotvec();angle=np.linalg.norm(error)
            correction=error*min(.8,np.radians(8)/max(angle,1e-10))*float(np.clip((measurement['lift_m']-.025)/.04,0,1));C=R.from_rotvec(correction).as_matrix()
            from scipy.optimize import least_squares
            candidate=self.base['grasp_candidate'];offset=np.array(candidate['palm'])-candidate['origin'];B=R.from_quat(candidate['quaternion_wxyz'],scalar_first=True).as_matrix()
            for side in active:
                arm=env.arm[side];mirror=np.diag([1,-1,1]) if side=='right' else np.eye(3);heading=np.radians(self.bearings[side]);seed=np.r_[env.data.qpos[arm['qa']],heading]
                low=np.r_[np.maximum(env.model.jnt_range[arm['jids'],0]+.012,self.q[side]-.4),heading-np.radians(15)];high=np.r_[np.minimum(env.model.jnt_range[arm['jids'],1]-.012,self.q[side]+.4),heading+np.radians(15)]
                if side=='left':low[1]=max(low[1],.03)
                else:high[1]=min(high[1],-.03)
                def residual(x):
                    sd.qpos[:]=env.data.qpos;sd.qpos[env.model.joint('waist_yaw_joint').qposadr[0]]=self.waist;sd.qpos[arm['qa']]=x[:7];mujoco.mj_kinematics(env.model,sd);z=R.from_euler('z',x[-1]).as_matrix();p=self.object_goal+C@z@mirror@offset;rotation=C@z@mirror@B@mirror
                    return np.r_[sd.xpos[arm['body']]-p,.18*R.from_matrix(rotation@sd.xmat[arm['body']].reshape(3,3).T).as_rotvec(),.0003*(x[:7]-self.q[side]),.0003*(x[-1]-heading)]
                fit=least_squares(residual,np.clip(seed,low+1e-8,high-1e-8),bounds=(low,high),max_nfev=35,ftol=1e-7,xtol=1e-7,gtol=1e-7);qtargets[side]=fit.x[:7]
                self.bearings[side]=float(np.degrees(fit.x[-1]))
        if self.cart_descent and self.phase in ('right_lower_cart','right_release','right_clear','done'):
            # Translate the nominal right wrist; retain its planned orientation.
            from scipy.optimize import least_squares
            sd=env.ikdata;arm=env.arm['right'];sd.qpos[:]=env.data.qpos;sd.qpos[arm['qa']]=qtargets['right'];sd.qpos[env.model.joint('waist_yaw_joint').qposadr[0]]=self.waist;mujoco.mj_kinematics(env.model,sd)
            target=sd.xpos[arm['body']].copy()-[0,0,self.cart_descent];rotation=sd.xmat[arm['body']].reshape(3,3).copy();seed=qtargets['right'].copy()
            low=np.maximum(env.model.jnt_range[arm['jids'],0]+.012,seed-.08);high=np.minimum(env.model.jnt_range[arm['jids'],1]-.012,seed+.08)
            def settle_residual(q):
                sd.qpos[arm['qa']]=q;mujoco.mj_kinematics(env.model,sd)
                return np.r_[sd.xpos[arm['body']]-target,.18*R.from_matrix(rotation@sd.xmat[arm['body']].reshape(3,3).T).as_rotvec(),.0003*(q-seed)]
            qtargets['right']=least_squares(settle_residual,seed,bounds=(low,high),max_nfev=25,gtol=1e-8).x
        self.last_targets={s:q.copy() for s,q in qtargets.items()}
        for side,qarm in qtargets.items():
            h=env.hand[side];q=self.hands[side].copy();m,d=env.model,env.data;mirror=np.diag([1,-1,1]) if side=='right' else np.eye(3)
            B=R.from_quat(self.base['grasp_candidate']['quaternion_wxyz'],scalar_first=True).as_matrix();actual_z=d.xmat[env.arm[side]['body']].reshape(3,3)@mirror@B.T@mirror;heading=np.arctan2(actual_z[1,0],actual_z[0,0]);z=R.from_euler('z',heading).as_matrix();normals=np.array(self.base['grasp_candidate']['normals'])@(tilt@z@mirror).T
            for k,finger in enumerate(('thumb','index','middle')):
                ids=h.finger_ids[finger];g=m.geom(side+'_'+finger+'_elastomer').id;jp=np.zeros((3,m.nv));jr=np.zeros_like(jp);mujoco.mj_jac(m,d,jp,jr,d.geom_xpos[g],int(m.geom_bodyid[g]));force=-normals[k]*self.effort[k]*self.blend[side]
                q[ids]+=jp[:,m.jnt_dofadr[h.jids[ids]]].T@force/m.actuator_gainprm[h.aids[ids],0]
            commands[side]=dict(joint_positions_rad=qarm.tolist(),hand=q.tolist(),contact_guard=False)
        return commands
