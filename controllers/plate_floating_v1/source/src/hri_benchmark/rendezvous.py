"""Held receiving pose, slow robot rendezvous, and measured transfer ordering."""
import numpy as np
from .human import HumanRig

class HeldReachClock:
    def sample(self,t):return min(float(t),2.8),('reach_to_receive' if t<2.8 else 'hold_receiving_pose')

class HeldReachHuman(HumanRig):
    def prepare_motion(self):
        super().prepare_motion()
        self.reach_q=self.solve_arm('L',np.array([.72,-.20,1.08]),self.rest_q)
    def pose(self,t):return super().pose(float(t) if self.action else min(float(t),2.8))

class TransferProtocol:
    """No timed ownership change. Inputs must be measured current-state evidence."""
    def __init__(self):
        self.phase='wait_receiver';self.last_time=None;self.since=None;self.events=[]
    def update(self,t,*,receiver_ready,robot_arrived,robot_holds,human_supports,robot_released,human_retains):
        if self.last_time is not None and t<self.last_time:raise ValueError('Time went backwards')
        if self.last_time==t:return self.phase
        gap=self.last_time is not None and t-self.last_time>.03+1e-10;self.last_time=t
        if gap:self.since=None
        if (self.phase in ('release','verify_takeover') and not human_supports) or (self.phase=='wait_human_support' and not robot_holds):
            self.events.append(dict(time=float(t),event='transfer_abort',before=self.phase,reason='lost_support'))
            self.phase='abort_lost_support';self.since=None;return self.phase
        requirements={
            'wait_receiver':(receiver_ready,'approach',.30),
            'approach':(receiver_ready and robot_arrived and robot_holds,'wait_human_support',.25),
            'wait_human_support':(receiver_ready and robot_arrived and robot_holds and human_supports,'release',.30),
            'release':(human_supports and robot_released,'verify_takeover',.20),
            'verify_takeover':(robot_released and human_retains,'retreat',.50),
        }
        if self.phase not in requirements:return self.phase
        valid,next_phase,dwell=requirements[self.phase]
        if valid:
            if self.since is None:self.since=t
            if t-self.since>=dwell-1e-10:
                self.events.append(dict(time=float(t),event='transfer_phase',before=self.phase,after=next_phase))
                self.phase=next_phase;self.since=None
        else:self.since=None
        return self.phase

class ContactTransferEvidence:
    """Current-state force/support measurements, separate from phase labels."""
    def __init__(self,obs,hand,object_name='package_0'):
        self.hand=hand;self.model=hand.model;self.name=object_name;self.previous=None
        self.body=self.model.body(object_name).id;self.reset_z=obs['bodies'][object_name]['position'][2]
        self.weight=float(self.model.body_mass[self.body])*9.81
    def measure(self,obs):
        obj=obs['bodies'][self.name];robot=obs['bodies']['right_hand_C_MC'];human=obs['bodies']['human_wrist.L']
        robot_fingers=set();robot_contact=False;human_up=0.;fixture=False
        fork_facts=None
        if self.name=='fork':
            from .fork import contact_regions
            fork_facts=contact_regions(self.model,obs)
        for c in obs['contacts']:
            ids=[int(self.model.geom_bodyid[g]) for g in c['geom_ids']]
            if self.body not in ids:continue
            k=ids.index(self.body);other=self.model.body(ids[1-k]).name
            if c['wrench_contact_frame'][0]<.05:continue
            if other.startswith('right_'):
                robot_contact=True
                for finger in ('thumb','index','middle','ring','pinky'):
                    if other.startswith('right_'+finger+'_'):robot_fingers.add(finger)
            elif other=='human_wrist.L' or (other.startswith('human_finger') and other.endswith('.L')):
                human_up+=float(c['force_world'][2])*(1 if k==1 else -1)
            else:fixture=True
        vr=np.array(obj['linear_velocity_world'])-robot['linear_velocity_world']
        vh=np.array(obj['linear_velocity_world'])-human['linear_velocity_world']
        support_point=np.array(obj['position'])
        if self.name=='fork':
            from scipy.spatial.transform import Rotation
            support_point+=Rotation.from_quat(obj['quaternion_wxyz'],scalar_first=True).apply([.095,0,0])
        grasp_distance=float(np.linalg.norm(support_point-human['position']))
        human_supports=human_up>=.7*self.weight and np.linalg.norm(vh)<.05 and grasp_distance<.18 and not fixture
        robot_holds=('thumb' in robot_fingers and len(robot_fingers)>=2 and obj['position'][2]-self.reset_z>.03 and np.linalg.norm(vr)<.03 and not fixture)
        if fork_facts is not None:
            robot_holds=robot_holds and fork_facts['robot_neck_contacts_only']
            human_supports=human_supports and fork_facts['human_handle_contacts_only'] and fork_facts['human_opposing_fingers'] and fork_facts['handle_points_to_receiver'] and not fork_facts['forbidden_fork_human_contact']
        open_error=np.max(np.abs(np.array(obs['qpos'])[self.hand.qa]-self.hand.preset('open')))
        return dict(robot_holds=bool(robot_holds),human_supports=bool(human_supports),
                    robot_released=bool(not robot_contact and open_error<.18),
                    human_retains=bool(human_supports and not robot_contact and np.linalg.norm(vh)<.02 and np.linalg.norm(obj['angular_velocity_world'])<.5),
                    human_upward_support_n=float(human_up),human_grasp_center_distance_m=grasp_distance,object_weight_n=self.weight,**({'fork_regions':fork_facts} if fork_facts is not None else {}))

class RendezvousPolicy:
    """Dry-run spatial coordination. No object pickup/transfer is asserted.

    The actor extends and holds. Robot follows a 4 cm/s Cartesian waypoint to an
    offset from the observed wrist, and remains there waiting for a held object.
    """
    def __init__(self,obs,hand,motion='linear',standoff=.32,object_name='package_0'):
        if motion not in ('linear','minimum_jerk'):raise ValueError('Unknown approach motion')
        self.standoff=standoff;self.motion=motion;self.approach_start=None;self.path_origin=None;self.path_duration=None
        self.home=np.array(obs['bodies']['right_hand_C_MC']['position']);self.command=self.home.copy()
        self.quat=obs['bodies']['right_hand_C_MC']['quaternion_wxyz'];self.last_time=obs['time']
        self.ready_since=None;self.arrival_since=None;self.phase='wait_receiver';self.events=[];self.completed_at=None;self.failure=None
        self.target=None;self.transfer=TransferProtocol();self.evidence=ContactTransferEvidence(obs,hand,object_name);self.hold_command=None
    def __call__(self,obs):
        t=obs['time'];dt=t-self.last_time
        if dt<0:raise ValueError('Time went backwards')
        self.last_time=t
        human=obs['bodies']['human_wrist.L'];hp=np.array(human['position']);hs=np.linalg.norm(human['linear_velocity_world'])
        ready=hp[0]<.78 and abs(hp[1]+.20)<.06 and hp[2]>1.02 and hs<.015
        palm=obs['bodies']['right_hand_C_MC'];pos=np.array(palm['position']);speed=np.linalg.norm(palm['linear_velocity_world'])
        if self.phase=='wait_receiver':
            self.ready_since=(self.ready_since if self.ready_since is not None else t) if ready else None
            if self.ready_since is not None and t-self.ready_since>=.30:
                self.target=hp+np.array([-self.standoff,0.,.03]);self.phase='approach_receiving_area'
                self.approach_start=t;self.path_origin=self.command.copy()
                self.path_duration=max(1.2,1.875*np.linalg.norm(self.target-self.command)/.10)
                self.events.append(dict(time=float(t),event='receiver_pose_ready',target_palm_position=self.target.tolist()))
        if self.phase=='approach_receiving_area':
            if not ready:self.failure='Receiver moved during approach';self.phase='hold_receiver_changed'
            else:
                delta=self.target-self.command;distance=np.linalg.norm(delta)
                if self.motion=='minimum_jerk':
                    u=np.clip((t-self.approach_start)/self.path_duration,0,1);blend=u**3*(10-15*u+6*u*u)
                    self.command=self.path_origin+(self.target-self.path_origin)*blend
                elif distance>0:self.command+=delta*min(1.,.04*dt/distance)
                arrived=np.linalg.norm(pos-self.target)<.012 and speed<.025 and np.linalg.norm(self.command-self.target)<.001
                self.arrival_since=(self.arrival_since if self.arrival_since is not None else t) if arrived else None
                if self.arrival_since is not None and t-self.arrival_since>=.30:
                    self.phase='wait_object_and_human_support';self.completed_at=float(t)
                    self.events.append(dict(time=float(t),event='spatial_rendezvous_complete',object_transfer=False))
        facts=self.evidence.measure(obs)
        self.transfer.update(t,receiver_ready=bool(ready),robot_arrived=bool(self.completed_at is not None and self.failure is None and self.target is not None and np.linalg.norm(pos-self.target)<.012 and speed<.025),
            **{k:facts[k] for k in ('robot_holds','human_supports','robot_released','human_retains')})
        if facts['robot_holds'] and self.hold_command is None:self.hold_command=np.array(obs['qpos'])[self.evidence.hand.qa].tolist()
        hand_target=self.hold_command if self.hold_command is not None else 'pregrasp'
        if self.transfer.phase in ('release','verify_takeover','retreat'):hand_target='open'
        if self.transfer.phase=='retreat':
            delta=self.home-self.command;distance=np.linalg.norm(delta)
            if distance>0:self.command+=delta*min(1.,.04*dt/distance)
        if self.transfer.phase=='abort_lost_support':
            self.failure='Object support lost; transfer aborted'
            hand_target=np.array(obs['qpos'])[self.evidence.hand.qa].tolist()
        error=float(np.linalg.norm(pos-(self.target if self.target is not None else self.home)))
        action={'right':dict(position=self.command.tolist(),quaternion_wxyz=self.quat,hand=hand_target,contact_guard=True)}
        return action,dict(stage=self.phase,command_phase=self.phase,position_error_m=error,palm_speed_m_s=float(speed),
            receiver_ready=bool(ready),receiver_speed_m_s=float(hs),palm_wrist_distance_m=float(np.linalg.norm(pos-hp)),
            transfer_phase=self.transfer.phase,physical_transfer_ready=facts['robot_holds'] and facts['human_supports'],support_evidence=facts)
