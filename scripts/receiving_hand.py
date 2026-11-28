"""Articulated MakeHuman receiver: smooth reach, collision-active finger closure.
Kinematic joints are force-limited motion commands, not biomechanical actuators.
"""
import numpy as np
import mujoco
from scipy.spatial.transform import Rotation as R
from hri_benchmark.human import HumanRig

def smooth(u):
 u=np.clip(u,0,1);return u**3*(10-15*u+6*u*u)

def continuous_euler(target,reference):
 # Equivalent Euler values nearest the preceding command avoid an unintended
 # full revolution when a small wrist adjustment crosses the +/-pi boundary.
 target=np.asarray(target);reference=np.asarray(reference)
 return target+2*np.pi*np.round((reference-target)/(2*np.pi))

class ReceivingHand(HumanRig):
 def __init__(self,spec):
  self.anatomical=bool(spec.get('anatomical_arm'))
  super().__init__(origin=spec['human_origin'],collision='mesh',fingers=True,twist_bones=self.anatomical,body_yaw=np.deg2rad(spec.get('body_yaw_degrees',0.)))
  self.prepare_motion();self.spec=spec;self.fit=spec['fit'];self.axes={k:np.array(v) for k,v in self.fit['finger_axes'].items()}
  self.grasp_fingers=spec.get('grasp_fingers',[1,2])
  if self.grasp_fingers not in ([1,2],[1,2,3]):raise ValueError('Supported receiving grasps are thumb/index or thumb/index/middle')
  self.open=np.array(spec.get('open_parameters',self.fit['finger_parameters']));self.current=self.open.copy();self.before=self.current.copy();self.target=self.current.copy();self.command_time=0.;self.active=False;self.last_forces=[0.]*len(self.grasp_fingers);self.supplement_z=0.;self.align_time=None;self.alignment_duration=.8;self.alignment_path=None
  expected=16 if 3 in self.grasp_fingers else 12
  if self.open.shape!=(expected,) or np.asarray(self.fit['finger_parameters']).shape!=(expected,):raise ValueError('Receiving grasp needs 12 pinch or 16 tripod parameters')
  if not np.isfinite(self.open).all() or not np.isfinite(self.fit['finger_parameters']).all():raise ValueError('Finger parameters must be finite')
  targets=np.asarray(spec.get('normal_force_targets_n',[2.5,2.8924]),dtype=float)
  if targets.shape!=(len(self.grasp_fingers),) or not np.isfinite(targets).all() or np.any(targets<=0):raise ValueError('One positive force target is required for each grasp finger')
  if spec.get('contact_targets_local') is not None:
   points=np.asarray(spec['contact_targets_local'],dtype=float)
   if points.shape!=(len(self.grasp_fingers),3) or not np.isfinite(points).all():raise ValueError('One finite 3D contact target is required for each grasp finger')
  for normal in spec.get('finger_outward_normals_local',{}).values():
   normal=np.asarray(normal,dtype=float)
   if normal.shape!=(3,) or not np.isfinite(normal).all() or abs(np.linalg.norm(normal)-1)>1e-6:raise ValueError('Finger outward normals must be unit vectors')
  for key,maximum in [('alignment_arch_m',.08),('thumb_opening_reserve_rad',.25)]:
   value=float(spec.get(key,0.))
   if not np.isfinite(value) or not 0<=value<=maximum:raise ValueError('Invalid bounded motion parameter: '+key)
  yielding=float(spec.get('robot_load_yield_m',0.))
  if not np.isfinite(yielding) or not 0<=yielding<=.008:raise ValueError('Robot load yield must be finite and at most 8 mm')
  if self.anatomical:
   from hri_benchmark.human_arm import prepare_receiver
   prepare_receiver(self);return
  self.arm_q=self.solve_wrist(np.array(spec['wrist_goal']),np.asarray(spec.get('initial_arm_seed',self.rest_q)))
  a={**self.rest_angles,'upperarm01.L':self.arm_q[:3],'lowerarm01.L':self.arm_q[3:]};p,rot=self.fk(a)
  self.goal_R=R.from_quat(spec['fork_quaternion'],scalar_first=True).as_matrix();wr=self.goal_R@np.array(self.fit['wrist_rotation']);self.wrist_angles=R.from_matrix(rot['lowerarm01.L'].T@wr).as_euler('xyz')
  self.wrist_position=p['wrist.L'];self.fork_position=self.wrist_position+self.goal_R@(np.array(self.fit['fork_origin'])-self.fit['wrist_position'])
  # Hold the open receiving hand beyond the handle until the robot arrives.
  # The final fork goal remains fixed; only the actor's waiting arm is offset.
  offset=np.asarray(spec.get('ready_wrist_offset_local',[0.,0.,0.]))
  if np.any(offset):
   self.arm_q=self.solve_wrist(self.wrist_position+self.goal_R@offset,self.arm_q)
   ready={**self.rest_angles,'upperarm01.L':self.arm_q[:3],'lowerarm01.L':self.arm_q[3:]};_,ready_rot=self.fk(ready)
   self.wrist_angles=R.from_matrix(ready_rot['lowerarm01.L'].T@wr).as_euler('xyz')
  self.ready_angles=self.angles(self.open,1.)
 def angles(self,x,reach,time=None):
  at=self.command_time if time is None else time
  if self.anatomical:
   from hri_benchmark.human_arm import receiver_coordinates
   arm=receiver_coordinates(self,at);q=self.rest_q+(arm-self.rest_q)*reach
   a=self.arm_model.angles(q);a.update(self.other_arm_model.angles(self.left_q))
  else:
   at=self.command_time if time is None else time;u=smooth((at-self.align_time)/self.alignment_duration) if self.align_time is not None else 1.;arm=self.arm_before+u*(self.arm_q-self.arm_before) if self.align_time is not None else self.arm_q;wrist=self.wrist_before+u*(self.wrist_angles-self.wrist_before) if self.align_time is not None else self.wrist_angles
   if self.align_time is not None and self.alignment_path is not None:
    samples=np.linspace(0,1,len(self.alignment_path['arm']));arm=np.array([np.interp(u,samples,np.array(self.alignment_path['arm'])[:,j]) for j in range(6)]);wrist=np.array([np.interp(u,samples,np.array(self.alignment_path['wrist'])[:,j]) for j in range(3)])
   q=self.rest_q+(arm-self.rest_q)*reach;a=dict(self.rest_angles);a.update({'upperarm01.L':q[:3],'lowerarm01.L':q[3:],'upperarm01.R':self.left_q[:3],'lowerarm01.R':self.left_q[3:]})
   a['wrist.L']=R.from_rotvec(R.from_euler('xyz',wrist).as_rotvec()*reach).as_euler('xyz');
  a['finger1-1.L']=x[:3]
  for n,u in [('finger1-2.L',x[3]),('finger1-3.L',x[4]),('finger2-1.L',x[5]),('finger2-2.L',x[7]),('finger2-3.L',x[8])]:a[n]=R.from_rotvec(self.axes[n]*u).as_euler('xyz')
  a['finger2-1.L']=(R.from_rotvec(np.array(self.spec['palm_normal_local'])*x[6])*R.from_euler('xyz',a['finger2-1.L'])).as_euler('xyz')
  for f in range(3,6):
   for j,u in enumerate(self.spec.get('other_finger_flexion',{}).get(str(f),[.40,.55,.40]),1):n=f'finger{f}-{j}.L';a[n]=R.from_rotvec(self.axes[n]*u).as_euler('xyz')
  if len(x)>=16:
   for j,u in enumerate(x[12:15],1):
    n=f'finger3-{j}.L';a[n]=R.from_rotvec(self.axes[n]*u).as_euler('xyz')
   a['finger3-1.L']=(R.from_rotvec(np.array(self.spec['palm_normal_local'])*x[15])*R.from_euler('xyz',a['finger3-1.L'])).as_euler('xyz')
  return a
 def pose(self,t):
  x=self.before+(self.target-self.before)*smooth((t-self.command_time)/.02)
  # Cache an unchanged receiving pose; physics still steps and checks contacts.
  static=t>=3. and (self.align_time is None or t>=self.align_time+self.alignment_duration)
  key=tuple(x)+tuple(self.arm_q)+tuple(self.wrist_angles) if static else None
  if key is not None and getattr(self,'_pose_key',None)==key:return self._pose_value
  value=self.fk(self.angles(x,smooth(t/3.),t))
  if key is not None:self._pose_key=key;self._pose_value=value
  return value
 def apply(self,m,d,t):
  p,rot=self.pose(t)
  if not hasattr(self,'_mocap_ids'):self._mocap_ids=np.array([int(m.body('human_'+n).mocapid[0]) for n in self.names])
  d.mocap_pos[self._mocap_ids]=np.array([p[n] for n in self.names])
  d.mocap_quat[self._mocap_ids]=R.from_matrix(np.array([rot[n] for n in self.names])).as_quat(scalar_first=True)
  return p,rot
 def solve_wrist(self,target,seed):
  if not self.spec.get('precision_wrist_ik'):return self.solve_arm('L',target,seed)
  from scipy.optimize import least_squares
  def residual(q):
   ps,_=self.fk({**self.rest_angles,'upperarm01.L':q[:3],'lowerarm01.L':q[3:]})
   return np.r_[40*(ps['wrist.L']-target),.0005*(q-seed)]
  q=least_squares(residual,seed,bounds=([-1.6,-2,-1.8,-.25,-2.5,-.25],[1.6,1.3,1.8,.25,.2,.25]),max_nfev=80).x
  if np.linalg.norm(residual(q)[:3])/40>.0001:raise ValueError('Receiving wrist IK exceeds 0.1 mm residual')
  return q
 def align_to_object(self,m,d):
  if self.anatomical:
   from hri_benchmark.human_arm import move_receiver
   obj=m.body('fork').id;OR=d.xmat[obj].reshape(3,3);op=d.xpos[obj];target=op+OR@(np.array(self.fit['wrist_position'])-self.fit['fork_origin'])
   move_receiver(self,target,OR@np.array(self.fit['wrist_rotation']),d.time,.8,arch=self.spec.get('alignment_arch_m',0.));self.fork_position=op.copy();self.goal_R=OR.copy();return
  self.alignment_duration=.8
  obj=m.body('fork').id;OR=d.xmat[obj].reshape(3,3);op=d.xpos[obj];target=op+OR@(np.array(self.fit['wrist_position'])-self.fit['fork_origin']);self.arm_before=self.arm_q.copy();self.wrist_before=self.wrist_angles.copy();self.arm_q=self.solve_wrist(target,self.arm_q);a={**self.rest_angles,'upperarm01.L':self.arm_q[:3],'lowerarm01.L':self.arm_q[3:]};p,rot=self.fk(a);self.wrist_angles=R.from_matrix(rot['lowerarm01.L'].T@OR@np.array(self.fit['wrist_rotation'])).as_euler('xyz');self.wrist_angles=continuous_euler(self.wrist_angles,self.wrist_before);self.align_time=float(d.time);self.fork_position=op.copy();self.goal_R=OR.copy()
  self.alignment_path=None
  if self.spec.get('cartesian_alignment'):
   wid=m.body('human_wrist.L').id;start=d.xpos[wid].copy();startR=d.xmat[wid].reshape(3,3).copy();endR=OR@np.array(self.fit['wrist_rotation']);turn=R.from_matrix(endR@startR.T).as_rotvec();qs=[self.arm_before.copy()];ws=[self.wrist_before.copy()];errors=[]
   for u in np.linspace(0,1,41)[1:]:
    goal=start+(target-start)*u;q=self.solve_wrist(goal,qs[-1]);a={**self.rest_angles,'upperarm01.L':q[:3],'lowerarm01.L':q[3:]};ps,rs=self.fk(a);errors.append(float(np.linalg.norm(ps['wrist.L']-goal)));qs.append(q);ws.append(R.from_matrix(rs['lowerarm01.L'].T@R.from_rotvec(turn*u).as_matrix()@startR).as_euler('xyz'))
   if max(errors)>.002:raise ValueError('Human Cartesian alignment exceeds 2 mm IK residual')
   ws=np.unwrap(np.array(ws),axis=0);self.arm_q=qs[-1];self.wrist_angles=ws[-1];self.alignment_path=dict(arm=np.array(qs).tolist(),wrist=ws.tolist(),maximum_ik_error_m=max(errors))
 def track_object(self,m,d):
  if self.anatomical:
   from hri_benchmark.human_arm import track_receiver
   obj=m.body('fork').id;OR=d.xmat[obj].reshape(3,3);op=d.xpos[obj];target=op+OR@(np.array(self.fit['wrist_position'])-self.fit['fork_origin'])
   track_receiver(self,target,OR@np.array(self.fit['wrist_rotation']),d.time);return
  # Bounded arm/wrist tracking while establishing contact. The carried fork can
  # settle in the robot pinch; do not leave the receiver frozen at an old pose.
  from scipy.optimize import least_squares
  obj=m.body('fork').id;wid=m.body('human_wrist.L').id;OR=d.xmat[obj].reshape(3,3)
  target=d.xpos[obj]+OR@(np.array(self.fit['wrist_position'])-self.fit['fork_origin'])
  wp=d.xpos[wid];delta=target-wp;length=np.linalg.norm(delta)
  if length>.0004:delta*=.0004/length
  target=wp+delta
  u=smooth((d.time-self.align_time)/self.alignment_duration) if self.align_time is not None else 1.
  current=self.arm_before+u*(self.arm_q-self.arm_before) if self.align_time is not None else self.arm_q.copy()
  before=self.wrist_before+u*(self.wrist_angles-self.wrist_before) if self.align_time is not None else self.wrist_angles.copy()
  def residual(q):
   a={**self.rest_angles,'upperarm01.L':q[:3],'lowerarm01.L':q[3:]};ps,_=self.fk(a)
   return np.r_[20*(ps['wrist.L']-target),.025*(q-current)]
  lo=np.maximum([-1.6,-2,-1.8,-.25,-2.5,-.25],current-.01);hi=np.minimum([1.6,1.3,1.8,.25,.2,.25],current+.01)
  q=least_squares(residual,np.clip(current,lo+1e-9,hi-1e-9),bounds=(lo,hi),max_nfev=12).x
  a={**self.rest_angles,'upperarm01.L':q[:3],'lowerarm01.L':q[3:]};_,rs=self.fk(a)
  WR=d.xmat[wid].reshape(3,3);desired=OR@np.array(self.fit['wrist_rotation']);rv=R.from_matrix(desired@WR.T).as_rotvec();angle=np.linalg.norm(rv)
  if angle>.01:rv*=.01/angle
  self.alignment_path=None;self.arm_before=current;self.wrist_before=before;self.arm_q=q;self.wrist_angles=R.from_matrix(rs['lowerarm01.L'].T@R.from_rotvec(rv).as_matrix()@WR).as_euler('xyz');self.wrist_angles=continuous_euler(self.wrist_angles,self.wrist_before);self.align_time=float(d.time);self.alignment_duration=.02
 def take_load(self,m,d):
  if self.spec.get('take_load_lift_m',.005)==0:
   self.active=False;return
  if self.anatomical:
   from hri_benchmark.human_arm import move_receiver
   wid=m.body('human_wrist.L').id
   move_receiver(self,d.xpos[wid]+np.array([0.,0.,self.spec.get('take_load_lift_m',.005)]),d.xmat[wid].reshape(3,3),d.time,.8);self.active=False;return
  self.alignment_path=None;self.alignment_duration=.8
  # Physical receiving cue: lift the articulated arm 5 mm, maintaining the grasp.
  self.arm_before=self.arm_q.copy();self.wrist_before=self.wrist_angles.copy()
  target=d.xpos[m.body('human_wrist.L').id]+np.array([0.,0.,self.spec.get('take_load_lift_m',.005)])
  desiredR=d.xmat[m.body('human_wrist.L').id].reshape(3,3).copy()
  self.arm_q=self.solve_wrist(target,self.arm_q)
  a={**self.rest_angles,'upperarm01.L':self.arm_q[:3],'lowerarm01.L':self.arm_q[3:]};p,rot=self.fk(a)
  self.wrist_angles=R.from_matrix(rot['lowerarm01.L'].T@desiredR).as_euler('xyz')
  self.wrist_angles=continuous_euler(self.wrist_angles,self.wrist_before)
  self.align_time=float(d.time);self.active=False
 def inputs(self):
  return dict(parameters=self.target.tolist(),active=self.active,command_time=self.command_time,alignment=None if self.align_time is None else dict(time=self.align_time,duration=self.alignment_duration,path=self.alignment_path,arm_before=self.arm_before.tolist(),arm=self.arm_q.tolist(),wrist_before=self.wrist_before.tolist(),wrist=self.wrist_angles.tolist()))
 def set_inputs(self,m,d,inputs):
  self.current=self.before+(self.target-self.before)*smooth((d.time-self.command_time)/.02);self.before=self.current.copy();self.target=np.array(inputs['parameters']);self.command_time=float(inputs['command_time']);self.active=bool(inputs['active'])
  a=inputs.get('alignment')
  if self.anatomical and a is not None:
   for q in [a['arm_before'],a['arm']]+(a['path']['arm'] if a.get('path') else []):self.arm_model.validate(q)
  if a is not None:self.align_time=a['time'];self.alignment_duration=a.get('duration',.8);self.alignment_path=a.get('path');self.arm_before=np.array(a['arm_before']);self.arm_q=np.array(a['arm']);self.wrist_before=np.array(a['wrist_before']);self.wrist_angles=np.array(a['wrist'])
 def update(self,m,d):
  t=float(d.time);self.current=self.before+(self.target-self.before)*smooth((t-self.command_time)/.02);self.before=self.current.copy();self.target=self.current.copy();self.command_time=t
  if not self.active:
   # Held commands still produce changing physical forces. Log current measured
   # contact, not the force sampled when finger motion was last active.
   self.last_forces=[0.]*len(self.grasp_fingers);obj=m.body('fork').id
   for ci,ct in enumerate(d.contact):
    if obj not in m.geom_bodyid[[ct.geom1,ct.geom2]]:continue
    for k,f in enumerate(self.grasp_fingers):
     if any(m.geom(g).name.startswith(f'human_finger{f}-') for g in (ct.geom1,ct.geom2)):
      w=np.zeros(6);mujoco.mj_contactForce(m,d,ci,w);self.last_forces[k]+=max(0.,float(w[0]))
   return self.inputs()
  if not hasattr(self,'activation_time'):self.activation_time=t
  age=t-self.activation_time
  # A feasible joint-space preshape closes first; contact feedback adds compliance.
  feed=(np.array(self.fit['finger_parameters'])[:9]-self.open[:9])*(smooth(age/1.2)-smooth((age-.02)/1.2))
  self.target[:9]+=feed
  if 3 in self.grasp_fingers:self.target[12:16]+=(np.array(self.fit['finger_parameters'])[12:16]-self.open[12:16])*(smooth(age/1.2)-smooth((age-.02)/1.2))
  obj=m.body('fork').id;og=m.geom('fork_handle').id;pads=[m.geom(f'human_finger{f}-3.L_collision').id for f in self.grasp_fingers]
  # Do not chase a dropped object or exceed the calibrated local motion envelope.
  handle=d.xpos[obj]+d.xmat[obj].reshape(3,3)@np.asarray(self.spec.get('grasp_center_local',[.095,0,0]));goal=self.fork_position+self.goal_R@np.asarray(self.spec.get('grasp_center_local',[.095,0,0]))
  if np.linalg.norm(handle-goal)>.045:self.active=False;return self.inputs()
  probe=mujoco.MjData(m);mujoco.mj_copyData(probe,m,d);self.last_forces=[]
  for k,g in enumerate(pads):
   prefix='human_finger'+str(k+1)+'-';force=0.;upward=0.;hits=[]
   for ci,ct in enumerate(d.contact):
    if obj not in m.geom_bodyid[[ct.geom1,ct.geom2]] or not any(m.geom(gg).name.startswith(prefix) for gg in [ct.geom1,ct.geom2]):continue
    w=np.zeros(6);mujoco.mj_contactForce(m,d,ci,w);force+=max(0,w[0]);gg=ct.geom1 if m.geom(ct.geom1).name.startswith(prefix) else ct.geom2;Nct=ct.frame[:3].copy()*(1 if gg==ct.geom1 else -1);upward+=(ct.frame.reshape(3,3).T@w[:3])[2]*(1 if gg==ct.geom1 else -1);hits.append((ct.pos.copy(),w[0],Nct,gg))
   self.last_forces.append(float(force))
   if self.spec.get('closure_feedback_mode')=='feedforward_only' or (self.spec.get('closure_feedback_mode')=='primitive_plus_support' and k<2):continue
   seg=np.zeros(6);gap=mujoco.mj_geomDistance(m,d,g,og,.2,seg)
   N=(seg[3:]-seg[:3])/gap if gap>1e-5 else -(d.xmat[obj].reshape(3,3)@np.asarray(self.spec.get('finger_outward_normals_local',{}).get(str(k+1),np.asarray(self.spec.get('grasp_axis_local',[0,0,1.]))*(1 if k in (0,2) else -1))))
   point=seg[:3] if gap>1e-5 else d.geom_xpos[g].copy()
   if hits and max(hit[1] for hit in hits)>.005:
    hit=max(hits,key=lambda h:h[1]);point=hit[0];N=hit[2];g=hit[3]
   tangential=np.zeros(3)
   if self.spec.get('feedback_mode')=='surface_centered':
    # Keep the inner fingertip surface centered on the handle while regulating
    # squeeze. A normal-only command can walk a fingertip off a thin edge.
    g=pads[k];outward=d.xmat[obj].reshape(3,3)@np.asarray(self.spec['grasp_axis_local'])*(1 if k==0 else -1)
    mid=m.geom_dataid[g];start=m.mesh_vertadr[mid];vertices=m.mesh_vert[start:start+m.mesh_vertnum[mid]]@d.geom_xmat[g].reshape(3,3).T+d.geom_xpos[g]
    height=vertices@outward;weights=np.exp(-3000*(height-height.min()));weights/=weights.sum();point=weights@vertices;N=-outward
    target=d.xpos[obj]+d.xmat[obj].reshape(3,3)@np.asarray(self.spec.get('grasp_center_local',[.095,0,0]));error=target-point;error-=N*np.dot(error,N)
    tangential=2.*error;speed=np.linalg.norm(tangential)
    if speed>.006:tangential*=.006/speed
   if self.spec.get('contact_targets_local') and age>=1.2:
    target=d.xpos[obj]+d.xmat[obj].reshape(3,3)@np.asarray(self.spec['contact_targets_local'][k]);error=target-point;error-=N*np.dot(error,N)
    tangential=self.spec.get('contact_center_gain',1.)*error;speed=np.linalg.norm(tangential)
    if speed>.004:tangential*=.004/speed
   local=d.geom_xmat[g].reshape(3,3).T@(point-d.geom_xpos[g]);indices=[list(range(5)),[5,6,7,8],[12,13,14,15]][k];J=[]
   for j in indices:
    x=self.current.copy();x[j]+=.0001;p,rot=self.fk(self.angles(x,1.))
    for n in self.names:
     i=int(m.body('human_'+n).mocapid[0]);probe.mocap_pos[i]=p[n];probe.mocap_quat[i]=R.from_matrix(rot[n]).as_quat(scalar_first=True)
    mujoco.mj_kinematics(m,probe);J.append((probe.geom_xpos[g]+probe.geom_xmat[g].reshape(3,3)@local-point)/.0001)
   J=np.array(J).T
   v=N*np.clip(self.spec.get('normal_force_gain',.001)*(self.spec.get('normal_force_targets_n',[2.5,2.8924,1.])[k]-force),-.006,.012)+tangential
   if getattr(self,'support_target_n',0)>0:
    # Regulate the measured force on the free fork. Only articulated finger
    # positions change; no forces/poses are written to the object.
    vertical=np.array([0.,0.,1.]);vertical-=N*np.dot(N,vertical)
    v+=vertical*np.clip(self.spec.get('support_force_gain',.004)*(self.support_target_n/len(pads)-upward),-.004,.004)
   dq=J.T@np.linalg.solve(J@J.T+1e-5*np.eye(3),v*.02)
   self.target[indices]+=np.clip(dq,-.02,.02)
  low=np.array([-1.2,-1.2,-1.2,-.3,-.3,-.3,-.4,-.3,-.3]);high=np.array([1.2,1.2,1.2,1.5,1.4,1.5,.4,1.5,1.4])
  self.target[:9]=np.clip(self.target[:9],self.current[:9]-.02,self.current[:9]+.02)
  fit=np.array(self.fit['finger_parameters'])[:9]
  self.target[:9]=np.clip(self.target[:9],np.maximum(low,np.minimum(self.open[:9],fit)-.3),np.minimum(high,np.maximum(self.open[:9],fit)+.3))
  if 3 in self.grasp_fingers:
   fit=np.array(self.fit['finger_parameters'])[12:16];low=np.array([0.,0.,0.,-.4]);high=np.array([1.5,1.5,1.4,.4])
   self.target[12:16]=np.clip(self.target[12:16],self.current[12:16]-.02,self.current[12:16]+.02)
   self.target[12:16]=np.clip(self.target[12:16],np.maximum(low,np.minimum(self.open[12:16],fit)-.3),np.minimum(high,np.maximum(self.open[12:16],fit)+.3))
  return self.inputs()
