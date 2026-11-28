"""Measured transitions for fork pickup, handle presentation, transfer and retreat."""
import numpy as np
import mujoco
from scipy.spatial.transform import Rotation as R
from hri_benchmark.rendezvous import ContactTransferEvidence
from hri_benchmark.fork import contact_regions
from receiving_hand import smooth
from release_hand import release_preshape,retreat_path

class FullForkPolicy:
 def __init__(self,env,candidate,planning=None):
  self.env=env;self.c=candidate;self.planning=planning;self.tracking_facts={};self.phase='pickup';self.events=[];self.since=None;self.phase_at=0.;self.completed=False;self.failure=None;self.retention_since=None
  self.evidence=ContactTransferEvidence(env.observe(),env.hand['right'],'fork');self.human_inputs=[]
 def enter(self,name,t):
  self.events.append(dict(time=float(t),before=self.phase,after=name));print(f'{t:.2f}s: {self.phase} -> {name}',flush=True);self.phase=name;self.phase_at=t;self.since=None
 def sustained(self,yes,t,duration):
  self.since=(self.since if self.since is not None else t) if yes else None
  return self.since is not None and t-self.since>=duration-1e-8
 def retention_ready(self,t,retains):
  # Human retention is already observable during finger opening after contact
  # separation. Carry that evidence into the next phase instead of idling again.
  self.retention_since=(self.retention_since if self.retention_since is not None else t) if retains else None
  return self.retention_since is not None and t-self.retention_since>=.6-1e-8
 def retreat_ready(self,t,retains,separation_m,palm_error_m):
  # Observe retention during retreat, then require both the retimed path and the
  # actual palm to reach the endpoint. No duplicate idle second after arrival.
  retained=self.sustained(retains and separation_m>.14,t,1.)
  return retained and t-self.phase_at>=self.retreat_duration-1e-8 and palm_error_m<.003
 def command(self,obs,action):
  env=self.env;m,d=env.model,env.data;t=d.time;obj=obs['bodies']['fork'];palm=obs['bodies']['right_hand_C_MC'];op=np.array(obj['position']);OR=R.from_quat(obj['quaternion_wxyz'],scalar_first=True).as_matrix();hp=np.array(palm['position']);HR=R.from_quat(palm['quaternion_wxyz'],scalar_first=True).as_matrix();facts=self.evidence.measure(obs)
  force=env.hand['right'].contacts(d,m.body('fork').id)[0];regions=contact_regions(m,obs)
  flow=getattr(env,'pickup_flow',None)
  pickup_ready=t>=13.-1e-8 and facts['robot_holds']
  if self.phase=='pickup' and flow:
   lifted=flow.lift_at is not None and t-flow.lift_at>=1.8-1e-8
   pickup_ready=self.sustained(lifted and facts['robot_holds'] and op[2]-self.evidence.reset_z>.10 and np.linalg.norm(hp-np.asarray(action['right']['position']))<.003,t,.12)
   if flow.failure:self.failure=flow.failure;self.enter('failed',t)
  if self.phase=='pickup' and (pickup_ready or t>15.):
   if pickup_ready:
    self.start_p=op.copy();self.start_R=OR.copy();self.local_position=HR.T@(op-hp);self.local_rotation=HR.T@OR;self.goal_p=env.human.fork_position.copy();self.goal_R=self.start_R.copy() if env.human.spec.get('preserve_pickup_orientation') else env.human.goal_R.copy();self.enter('present_handle',t)
    if self.planning:
     from hri_benchmark.object_plan import GraspTracker
     self.grasp_tracker=GraspTracker(self.local_position,self.local_rotation)
   elif t>15:self.failure='No retained neck grip after pickup';self.enter('failed',t)
  if self.phase in ('present_handle','human_grip','human_take_load') and sum(force.values())<.05 and t-self.phase_at>.3:
   self.failure='Robot lost fork contact before supported release';self.enter('failed',t)
  goal_error=float(np.linalg.norm(op-env.human.fork_position));angle_error=float(R.from_matrix((self.goal_R if hasattr(self,'goal_R') else env.human.goal_R)@OR.T).magnitude())
  if self.phase=='present_handle' and self.planning:
   try:
    self.tracking_facts=self.grasp_tracker.update(HR.T@(op-hp),HR.T@OR,env.control_dt)
    self.local_position=self.grasp_tracker.p.copy();self.local_rotation=self.grasp_tracker.rotation.copy()
   except ValueError as exc:self.failure=str(exc);self.enter('failed',t)
  if self.phase=='present_handle':
   u=smooth((t-self.phase_at)/6.);v=smooth((t-self.phase_at)/4.5);refp=self.start_p+(self.goal_p-self.start_p)*u;refR=R.from_rotvec(R.from_matrix(self.goal_R@self.start_R.T).as_rotvec()*v).as_matrix()@self.start_R
   targetR=refR@self.local_rotation.T;targetp=refp-targetR@self.local_position
   action['right']['position']=targetp.tolist();action['right']['quaternion_wxyz']=R.from_matrix(targetR).as_quat(scalar_first=True).tolist()
   ready=t-self.phase_at>=6 and goal_error<(self.planning['goal']['position_tolerance_m'] if self.planning else .04) and regions['handle_points_to_receiver'] and facts['robot_holds']
   if self.planning:ready=ready and angle_error<self.planning['goal']['orientation_tolerance_rad']
   if self.sustained(ready,t,.25):self.enter('human_grip',t);env.human.align_to_object(m,d);self.delivery_p=targetp.copy();self.delivery_R=targetR.copy();self.receiver_alignment_done_at=t+env.human.alignment_duration
   if t-self.phase_at>13:self.failure='Object presentation did not settle within pose tolerance';self.enter('failed',t)
  if self.phase=='human_grip':
   env.human.active=t>getattr(self,'receiver_alignment_done_at',self.phase_at+.8);action['right']['position']=self.delivery_p.tolist();action['right']['quaternion_wxyz']=R.from_matrix(self.delivery_R).as_quat(scalar_first=True).tolist()
   grasped=regions['human_handle_contacts_only'] and regions['human_opposing_fingers'] and len(env.human.last_forces)>=2 and min(env.human.last_forces[:2])>1.5 and (len(env.human.last_forces)==2 or env.human.last_forces[2]>.2)
   closure_done=hasattr(env.human,'activation_time') and t-env.human.activation_time>=1.2
   force_targets=np.asarray(env.human.spec.get('normal_force_targets_n',[2.5,2.8924]));force_settled=len(env.human.last_forces)==len(force_targets) and max(abs(np.asarray(env.human.last_forces)-force_targets))<=.75
   grasped=grasped and closure_done and force_settled
   if self.sustained(grasped,t,.30):self.enter('human_take_load',t);env.human.take_load(m,d)
   if self.phase=='human_grip' and env.human.active and env.human.spec.get('track_object_during_grip'):env.human.track_object(m,d)
   if t-self.phase_at>10:self.failure='Human did not establish measured opposing handle support';self.enter('failed',t)
  if self.phase=='human_take_load':
   env.human.active=bool(env.human.spec.get('maintain_grip_during_load'));env.human.support_target_n=env.human.spec.get('support_weight_fraction',0.)*facts['object_weight_n'];action['right']['position']=self.delivery_p.tolist();action['right']['quaternion_wxyz']=R.from_matrix(self.delivery_R).as_quat(scalar_first=True).tolist()
   # Small commanded arm settling unloads the neck pinch while the human
   # holds still. Only robot joint actuators move; the object stays free.
   yield_distance=env.human.spec.get('robot_load_yield_m',0.)*smooth((t-self.phase_at)/env.human.spec.get('load_yield_duration_s',1.5))
   action['right']['position'][2]-=yield_distance
   share=env.human.spec.get('robot_weight_yield_fraction',0.)*smooth((t-self.phase_at)/env.human.spec.get('load_yield_duration_s',1.5))
   if share:
    # Yield the index's gravity feedforward only after opposing human contact.
    # Keep the neck pinch closed until the unchanged support gate passes.
    hand=env.hand['right'];gid=m.geom('right_index_elastomer').id;objid=m.body('fork').id
    contacts=[ct.pos.copy() for ct in d.contact if objid in m.geom_bodyid[[ct.geom1,ct.geom2]] and any(m.body(int(m.geom_bodyid[g])).name.startswith('right_index_') for g in [ct.geom1,ct.geom2])]
    point=np.mean(contacts,axis=0) if contacts else d.geom_xpos[gid].copy();jp=np.zeros((3,m.nv));jr=np.zeros((3,m.nv));mujoco.mj_jac(m,d,jp,jr,point,int(m.geom_bodyid[gid]));ids=hand.finger_ids['index'];dofs=m.jnt_dofadr[hand.jids[ids]];q=np.array(action['right']['hand']);q[ids]-=(jp[:,dofs].T@np.array([0.,0.,facts['object_weight_n']*share]))/m.actuator_gainprm[hand.aids[ids],0];action['right']['hand']=q.tolist()
   if self.sustained(facts['human_supports'] and facts['robot_holds'],t,.30):
    self.release_q=np.array(action['right']['hand']);self.release_goal,self.release_fit=release_preshape(m,d,env.hand['right'],env.human.spec.get('release_clearance_m',0.),env.human.spec.get('thumb_opening_reserve_rad',0.));self.release_p=hp.copy();self.release_R=HR.copy();self.enter('robot_release',t)
   if t-self.phase_at>8:self.failure='Human grasp did not take the measured object load';self.enter('failed',t)
  if self.phase in ('robot_release','human_retention','retreat','complete'):
   if env.human.spec.get('maintain_grip_after_release'):env.human.active=True
   u=smooth((t-self.phase_at)/2.) if self.phase=='robot_release' else 1.
   action['right']['hand']=(self.release_q+(self.release_goal-self.release_q)*u).tolist();action['right']['position']=self.release_p.tolist();action['right']['quaternion_wxyz']=R.from_matrix(self.release_R).as_quat(scalar_first=True).tolist()
   no_robot=sum(force.values())<.02;retains=facts['human_supports'] and no_robot and np.linalg.norm(obj['linear_velocity_world'])<.025 and np.linalg.norm(obj['angular_velocity_world'])<.5
   retention_ready=self.retention_ready(t,retains)
   if self.phase=='robot_release' and t-self.phase_at>=2.:
    if self.sustained(no_robot and facts['human_supports'],t,.2):self.release_p=hp.copy();self.enter('human_retention',t)
   elif self.phase=='human_retention':
    if retention_ready:
     self.retreat_vector,self.retreat_fit=retreat_path(env,self.release_goal)
     if self.retreat_vector is None:self.failure='No collision-clear retreat path';self.enter('failed',t)
     else:self.retreat_duration=self.retreat_fit['selected']['duration_s'];self.enter('retreat',t)
   if self.phase in ('retreat','complete'):
    action['right']['position']=(self.release_p+self.retreat_vector*smooth((t-self.phase_at)/self.retreat_duration)).tolist() if self.phase=='retreat' else (self.release_p+self.retreat_vector).tolist()
    if self.phase=='retreat' and self.retreat_ready(t,retains,float(np.linalg.norm(hp-op)),float(np.linalg.norm(hp-(self.release_p+self.retreat_vector)))):self.completed=True;self.enter('complete',t)
   if self.phase=='robot_release' and t-self.phase_at>7:self.failure='Robot could not separate from the supported fork';self.enter('failed',t)
   if not facts['human_supports'] and t-self.phase_at>.3 and self.phase in ('human_retention','retreat'):
    self.failure='Human support lost after robot release';self.enter('failed',t)
  if self.phase=='failed':action={'right':dict(position=hp.tolist(),quaternion_wxyz=palm['quaternion_wxyz'],hand=np.array(obs['qpos'])[env.hand['right'].qa].tolist(),contact_guard=True)}
  human_input=env.human.update(m,d);self.human_inputs.append(human_input)
  return action,dict(phase=self.phase,goal_error_m=goal_error,orientation_error_rad=angle_error,**facts,**self.tracking_facts,robot_finger_force_n=force,human_control_forces_n=env.human.last_forces)
