"""Agent-facing physics environment: observation -> pose/hand command -> step."""
import numpy as np
import mujoco
from scipy.spatial.transform import Rotation
from .hand_control import W01Controller
from .human import HumanRig
from .observations import observe,metadata
from .coordination import HumanClock
from .grasp_gate import PhysicalGraspMonitor,ReceivingClock
from .rendezvous import HeldReachHuman,HeldReachClock

class WorkcellEnv:
    def __init__(self,xml,human=None,profile="smooth",human_config=None,control_dt=.02,audit=False,ready_reset=True,receive_object=None,human_mode='independent',park_left=False,human_spec=None,rendezvous_motion='linear',rendezvous_standoff=.32,interpolate_ik=False,transfer_object='package_0'):
        self.model=m=mujoco.MjModel.from_xml_path(str(xml));self.data=d=mujoco.MjData(m);self.ikdata=mujoco.MjData(m)
        if profile not in ('legacy','smooth','faster'):raise ValueError('Unknown motion profile')
        self.transfer_object=transfer_object
        self.interpolate_ik=interpolate_ik;self.rendezvous_standoff=rendezvous_standoff;self.rendezvous_motion=rendezvous_motion
        self.profile=profile;self.control_dt=float(control_dt);self.dt=float(m.opt.timestep)
        self.substeps=round(self.control_dt/self.dt)
        if self.substeps<1 or abs(self.substeps*self.dt-self.control_dt)>1e-10:raise ValueError('Control period must be an integer number of physics steps')
        self.tick=0;self.clock=HumanClock(**(human_config or {}));self.audit_enabled=audit;self.audit_rows=[]
        from .contact_metrics import HumanContactMeter
        self.contact_meter=HumanContactMeter(self.model)
        if human_mode not in ('independent','held_receive'):raise ValueError('Unknown human mode')
        if human_mode=='held_receive' and (receive_object is not None or any((human_config or {}).values())):raise ValueError('Held receiving pose and grasp-triggered clip are separate modes')
        self.human=(HeldReachHuman(**(human_spec or {})) if human_mode=='held_receive' else (human or HumanRig(**(human_spec or {}))))
        if human_mode=='held_receive':
            from .human_profiles import HumanActionClock
            self.clock=HumanActionClock(human_spec['action']) if human_spec and human_spec.get('action') else HeldReachClock()
        self.hand={s:W01Controller(m,s,vmax=.8,amax=2.5,smooth=profile!='legacy') for s in ('left','right')}
        self.arm={};self.previous=None
        for s in self.hand:
            names=[s+'_'+n+'_joint' for n in ('shoulder_pitch','shoulder_roll','shoulder_yaw','elbow','wrist_roll','wrist_pitch','wrist_yaw')]
            ids=[m.joint(n).id for n in names]
            self.arm[s]=dict(jids=ids,qa=m.jnt_qposadr[ids],da=m.jnt_dofadr[ids],aids=[m.actuator(n).id for n in names],body=m.body(s+'_hand_C_MC').id)
            for name,angle in [('shoulder_pitch',-.8),('shoulder_roll',.3 if s=='left' else -.3),('elbow',1.0)]:d.qpos[m.joint(s+'_'+name+'_joint').qposadr[0]]=angle
        d.ctrl[:]=d.qpos[m.jnt_qposadr[m.actuator_trnid[:,0]]]
        self.human.apply(m,d,0);mujoco.mj_forward(m,d)
        self.arm_velocity={s:np.zeros(7) for s in self.arm};self.arm_commands={s:d.ctrl[a['aids']].copy() for s,a in self.arm.items()}
        self.schema=metadata(m);self.schema['control_dt']=self.control_dt;self.last_ik={}
        if ready_reset:
            # Benchmark reset: open hand already above the board. This is an
            # initialized configuration, not a demonstrated collision-free lift.
            for side in (('right','left') if park_left else ('right',)):
                a=self.arm[side];target=d.xpos[a['body']].copy()+np.array([-.04,0.,.12])
                d.qpos[a['qa']]=self.ik(side,target,d.xquat[a['body']].copy())
                d.ctrl[a['aids']]=d.qpos[a['qa']];self.arm_commands[side]=d.ctrl[a['aids']].copy()
                mujoco.mj_forward(m,d)
        self.ik_reference_targets={s:q.copy() for s,q in self.arm_commands.items()}
        self.orientation={s:d.xquat[a['body']].copy() for s,a in self.arm.items()}
        self.arm_da=np.concatenate([a['da'] for a in self.arm.values()]);self.hand_da=np.concatenate([m.jnt_dofadr[h.jids] for h in self.hand.values()])
        self.geom_categories=[g['category'] for g in self.schema['geoms']]
        self.contact_body_names=[m.body(int(b)).name or '' for b in m.geom_bodyid]
        self.contact_geom_names=[m.geom(g).name or '' for g in range(m.ngeom)]
        self.human_wrist_ids=[m.body('human_wrist.'+s).id for s in ('L','R')]
        self.last_palm=np.array([d.xpos[a['body']].copy() for a in self.arm.values()])
        self.last_arm_qvel=d.qvel[self.arm_da].copy();self.last_hand_qvel=d.qvel[self.hand_da].copy()
        self.last_arm_acc=np.zeros(len(self.arm_da));self.last_ctrl=d.ctrl.copy();self.last_ctrl_v=np.zeros(m.nu)
        self.waist_command=None;self.waist_velocity=0.
        self.grasp_monitor=None
        if receive_object is not None:
            if any((human_config or {}).values()):raise ValueError('Receiving mode uses a grasp-triggered reaction, not a scheduled delay')
            self.grasp_monitor=PhysicalGraspMonitor(m,d,receive_object)
            self.clock=ReceivingClock(self.grasp_monitor)

    def ik(self,side,position,quat=None):
        m=self.model;d=self.ikdata;a=self.arm[side];d.qpos[:]=self.data.qpos
        desiredR=Rotation.from_quat(quat,scalar_first=True).as_matrix() if quat is not None else self.data.xmat[a['body']].reshape(3,3).copy()
        jp=np.zeros((3,m.nv));jr=np.zeros((3,m.nv));pos=np.asarray(position)
        for _ in range(80):
            mujoco.mj_kinematics(m,d);mujoco.mj_comPos(m,d)
            ep=pos-d.xpos[a['body']];er=Rotation.from_matrix(desiredR@d.xmat[a['body']].reshape(3,3).T).as_rotvec()
            if np.linalg.norm(ep)<.002 and np.linalg.norm(er)<.02:break
            mujoco.mj_jacBody(m,d,jp,jr,a['body']);J=np.vstack([jp[:,a['da']],.18*jr[:,a['da']]])
            dq=J.T@np.linalg.solve(J@J.T+1e-4*np.eye(6),np.r_[ep,.18*er]);d.qpos[a['qa']]=np.clip(d.qpos[a['qa']]+np.clip(dq,-.08,.08),m.jnt_range[a['jids'],0]+.01,m.jnt_range[a['jids'],1]-.01)
        mujoco.mj_kinematics(m,d)
        self.last_ik[side]=dict(position_error_m=float(np.linalg.norm(pos-d.xpos[a['body']])),orientation_error_rad=float(np.linalg.norm(Rotation.from_matrix(desiredR@d.xmat[a['body']].reshape(3,3).T).as_rotvec())))
        return d.qpos[a['qa']].copy()

    def observe(self):
        if self.previous is not None and self.previous['time']==self.data.time:return self.previous
        obs=observe(self.model,self.data,self.previous);self.previous=obs;return obs

    def step(self,action):
        """action: {right/left: {position:[x,y,z], quaternion_wxyz:[...],
        hand:'open'|'relaxed'|'pregrasp'|'pinch'|'tripod'|'power' or 22 radians,
        contact_guard:bool}}. Position is palm root, not the old assisted site.
        Unspecified arms hold. No equality weld or object pose writes are available.
        """
        m,d=self.model,self.data
        if not isinstance(action,dict) or set(action)-{'left','right','waist_yaw_rad'}:raise ValueError('Action keys must be left/right/waist_yaw_rad')
        waist_target=None
        if 'waist_yaw_rad' in action:
            waist_target=float(action['waist_yaw_rad']);wj=m.joint('waist_yaw_joint');wa=m.actuator('waist_yaw_joint').id
            if not np.isfinite(waist_target) or not m.jnt_range[wj.id,0]+.01<=waist_target<=m.jnt_range[wj.id,1]-.01:raise ValueError('Waist command outside limits')
            if self.waist_command is None:self.waist_command=float(d.ctrl[wa])
        targets={};hand_targets={}
        for side,a in self.arm.items():
            spec=action.get(side,{})
            if set(spec)-{'position','quaternion_wxyz','hand','contact_guard','joint_positions_rad'}:raise ValueError('Unknown command field')
            if 'joint_positions_rad' in spec:
                if 'position' in spec or 'quaternion_wxyz' in spec:raise ValueError('Choose joint or Cartesian arm command')
                joint_target=np.asarray(spec['joint_positions_rad'],float)
                if joint_target.shape!=(7,) or not np.isfinite(joint_target).all() or np.any(joint_target<m.jnt_range[a['jids'],0]+.01) or np.any(joint_target>m.jnt_range[a['jids'],1]-.01):raise ValueError('Arm joint command outside limits')
                targets[side]=joint_target.copy()
            elif 'position' in spec:
                pos=np.asarray(spec['position']);q=np.asarray(spec.get('quaternion_wxyz',d.xquat[a['body']] if self.profile=='legacy' else self.orientation[side]))
                if pos.shape!=(3,) or q.shape!=(4,) or not np.isfinite(np.r_[pos,q]).all() or abs(np.linalg.norm(q)-1)>.001:raise ValueError('Invalid pose')
                targets[side]=self.ik(side,pos,q)
                if self.profile!='legacy':self.orientation[side]=q.copy()
            else:targets[side]=self.arm_commands[side].copy()
            hand_targets[side]=spec.get('hand',self.hand[side].command if self.hand[side].command is not None else 'open')
        self.audit_rows=[]
        for substep in range(self.substeps):
            u=(substep+1)/self.substeps;blend=u**3*(10-15*u+6*u*u)
            for side,a in self.arm.items():
                cmd=self.arm_commands[side]
                reference=self.ik_reference_targets[side]+blend*(targets[side]-self.ik_reference_targets[side]) if self.interpolate_ik else targets[side]
                err=reference-cmd
                v=self.arm_velocity[side]
                if self.profile=='legacy':
                    wanted=np.sign(err)*np.minimum(.65,np.sqrt(2*1.5*np.abs(err)))
                    v+=np.clip(wanted-v,-1.5*self.dt,1.5*self.dt)
                else:
                    vmax,amax,omega=(.85,2.,10.) if self.profile=='faster' else (.65,1.5,8.)
                    acc=np.clip(omega**2*err-2*omega*v,-amax,amax)
                    v[:]=np.clip(v+acc*self.dt,-vmax,vmax)
                delta=v*self.dt;hit=(delta*err>=0)&(np.abs(delta)>np.abs(err));delta[hit]=err[hit];v[hit]=0
                cmd+=delta;d.ctrl[a['aids']]=cmd
                self.hand[side].update(d,hand_targets[side],self.dt,contact_guard=action.get(side,{}).get('contact_guard',True),return_contacts=False)
            if waist_target is not None:
                acc=np.clip(100*(waist_target-self.waist_command)-20*self.waist_velocity,-1.2,1.2)
                self.waist_velocity=float(np.clip(self.waist_velocity+acc*self.dt,-.6,.6))
                change=self.waist_velocity*self.dt;error=waist_target-self.waist_command
                if change*error>=0 and abs(change)>abs(error):change=error;self.waist_velocity=0.
                self.waist_command+=change;d.ctrl[wa]=self.waist_command
            self.human.apply(m,d,self.clock.sample(d.time)[0])
            if self.grasp_monitor is not None:
                mujoco.mj_forward(m,d)
                self.clock.update(d)
            old=d.time;mujoco.mj_step(m,d);self.tick+=1
            if d.time<=old or any(d.warning[w].number for w in (mujoco.mjtWarning.mjWARN_BADQACC,mujoco.mjtWarning.mjWARN_BADQVEL,mujoco.mjtWarning.mjWARN_BADQPOS)):raise FloatingPointError('Unstable physics')
            if abs(d.time-self.tick*self.dt)>1e-8:raise RuntimeError('Simulation clock drift')
            if self.audit_enabled:self._audit_substep(old)
        self.ik_reference_targets={s:q.copy() for s,q in targets.items()}
        self.human.apply(m,d,self.clock.sample(d.time)[0]);mujoco.mj_forward(m,d)
        return self.observe()

    def _audit_substep(self, contact_time):
        # Contact/transforms describe the force-evaluation state at interval start;
        # qvel is the integrated interval-end velocity. Preserve both timestamps.
        m,d=self.model,self.data
        contact_summary=self.contact_meter.update(d,self.dt,contact_time)
        contacts=[];fixture_contacts=[];human_count=0;fixture_count=0
        for i,c in enumerate(d.contact):
            cats={self.geom_categories[c.geom1],self.geom_categories[c.geom2]}
            if cats=={'robot','human'}:
                human_count+=1;w=np.zeros(6);mujoco.mj_contactForce(m,d,i,w)
                contacts.append(dict(geom_ids=[int(c.geom1),int(c.geom2)],distance_m=float(c.dist),normal_force_n=float(w[0])))
            if cats=={'robot','fixture'} and m.geom(c.geom1).name!='floor' and m.geom(c.geom2).name!='floor':
                fixture_count+=1;w=np.zeros(6);mujoco.mj_contactForce(m,d,i,w)
                fixture_contacts.append(dict(geom_ids=[int(c.geom1),int(c.geom2)],distance_m=float(c.dist),normal_force_n=float(w[0])))
        palm=np.array([d.xpos[a['body']].copy() for a in self.arm.values()])
        speed=np.linalg.norm(palm-self.last_palm,axis=1)/self.dt;self.last_palm=palm
        distance=min(np.linalg.norm(p-w) for p in palm for w in d.xpos[self.human_wrist_ids])
        aq=d.qvel[self.arm_da].copy();hq=d.qvel[self.hand_da].copy()
        acc=(aq-self.last_arm_qvel)/self.dt;hacc=(hq-self.last_hand_qvel)/self.dt
        jerk=(acc-self.last_arm_acc)/self.dt;cv=(d.ctrl-self.last_ctrl)/self.dt;ca=(cv-self.last_ctrl_v)/self.dt
        self.audit_rows.append(dict(time=float(d.time),contact_state_time=float(contact_time),
            arm_speed_max=float(np.max(np.abs(aq))),hand_speed_max=float(np.max(np.abs(hq))),
            arm_acceleration_max=float(np.max(np.abs(acc))),hand_acceleration_max=float(np.max(np.abs(hacc))),
            arm_jerk_max=float(np.max(np.abs(jerk))),arm_acceleration_squared_mean=float(np.mean(acc**2)),
            palm_speed_max=float(max(speed)),palm_wrist_center_distance_m=float(distance),
            human_robot_contact_pairs=human_count,robot_fixture_contact_pairs_excluding_floor=fixture_count,
            human_contacts=contacts,human_contact_measurements=contact_summary,fixture_contacts=fixture_contacts,ctrl=d.ctrl.tolist(),command_velocity_max=float(max(abs(cv))),command_acceleration_max=float(max(abs(ca)))))
        self.last_arm_qvel=aq;self.last_hand_qvel=hq;self.last_arm_acc=acc
        self.last_ctrl=d.ctrl.copy();self.last_ctrl_v=cv
