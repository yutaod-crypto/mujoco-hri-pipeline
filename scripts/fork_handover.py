"""G1/W01 top-down fork pickup, measured human transfer and retreat."""
import argparse,gzip,hashlib,json,time,xml.etree.ElementTree as E
from pathlib import Path
import numpy as np,mujoco,h5py
from scipy.optimize import least_squares
from hri_benchmark.scene import ROOT,numbers
from hri_benchmark.workcell_env import WorkcellEnv
from hri_benchmark.observations import observe,cameras
from hri_benchmark.fork import contact_regions
from receiving_hand import ReceivingHand
from full_fork_policy import FullForkPolicy

BASE=ROOT/'assets/generated/templates/fork_base'
def setup(xml,config):
 args=dict(config['environment']);args['human_mode']='independent';args['human_spec']=None
 env=WorkcellEnv(xml,human=ReceivingHand(config['receiver']),**args);m,d=env.model,env.data;arm=env.arm['right'];h=env.hand['right'];c=config['candidate']
 d.qpos[arm['qa']]=c['arm_q'];mujoco.mj_forward(m,d)
 if c.get('retargeted'):
  d.qpos[arm['qa']]=env.ik('right',c['palm_position'],c['palm_quaternion']);mujoco.mj_forward(m,d)
 goal=np.array(c['palm_position'])+c['approach_offset']
 d.qpos[arm['qa']]=env.ik('right',goal,c['palm_quaternion']);d.qpos[h.qa]=c['q']
 d.ctrl[arm['aids']]=d.qpos[arm['qa']];d.ctrl[h.aids]=d.qpos[h.qa]
 env.arm_commands['right']=d.ctrl[arm['aids']].copy();env.arm_velocity['right'][:]=0;env.ik_reference_targets['right']=env.arm_commands['right'].copy();env.orientation['right']=np.array(c['palm_quaternion']);h.command=d.qpos[h.qa].copy();h.velocity[:]=0
 mujoco.mj_forward(m,d);env.last_palm=np.array([d.xpos[a['body']].copy() for a in env.arm.values()]);env.last_ctrl=d.ctrl.copy();env.previous=None
 env.pickup_flow=PickupFlow() if c.get('pickup_flow') else None
 return env

def close_fit(m,c):
 from hri_benchmark.hand_control import W01Controller
 d=mujoco.MjData(m);h=W01Controller(m);q=np.array(c['q']);oa=int(m.joint('fork_free').qposadr[0]);d.qpos[oa:oa+3]=c['position']
 names=[f'right_{n}_joint' for n in ('shoulder_pitch','shoulder_roll','shoulder_yaw','elbow','wrist_roll','wrist_pitch','wrist_yaw')];d.qpos[[m.joint(n).qposadr[0] for n in names]]=c['arm_q']
 pads=[m.geom('right_thumb_elastomer').id,m.geom('right_index_elastomer').id];neck=m.geom('fork_neck').id;obj=m.body('fork').id
 hg=[g for g in range(m.ngeom) if m.geom(g).name.startswith(('right_thumb','right_index')) and m.geom_contype[g]];og=[g for g in range(m.ngeom) if m.geom_bodyid[g]==obj and m.geom_contype[g]]
 def fun(x):
  full=q.copy();full[:9]=x;d.qpos[h.qa]=h.clip(full);mujoco.mj_forward(m,d);res=[]
  for k,g in enumerate(pads):
   mid=m.geom_dataid[g];a=m.mesh_vertadr[mid];vertices=m.mesh_vert[a:a+m.mesh_vertnum[mid]]@d.geom_xmat[g].reshape(3,3).T+d.geom_xpos[g]
   point=vertices[np.argmin(vertices[:,2]) if k==0 else np.argmax(vertices[:,2])]
   desired_z=c['position'][2]+(.0015-.0005 if k==0 else -.0015+.0005)
   res.append(350*(point[2]-desired_z))
   res.extend(10*(point[:2]-(np.array(c['position'])[:2]+[.005,0])))
  for g in hg:
   if g in pads:continue
   for o in og:
    allow=.0008 if g in pads and o==neck else 0
    res.append(600*min(0,mujoco.mj_geomDistance(m,d,g,o,.02,None)+allow))
  for g in hg:
   if not m.geom(g).name.startswith('right_thumb'):continue
   for g2 in hg:
    if m.geom(g2).name.startswith('right_index'):res.append(600*min(0,mujoco.mj_geomDistance(m,d,g,g2,.02,None)))
  res.extend(.2*(x-q[:9]));return res
 sol=least_squares(fun,np.clip(q[:9],h.low[:9]+1e-6,h.high[:9]-1e-6),bounds=(h.low[:9]+1e-6,h.high[:9]-1e-6),max_nfev=120,diff_step=1e-4)
 target=q.copy();target[:9]=sol.x;return h.clip(target).tolist(),float(sol.cost)

def smooth(x):x=np.clip(x,0,1);return x**3*(10-15*x+6*x*x)

class PickupFlow:
 """Overlap finger motion and leave the surface only after measured neck grip."""
 def __init__(self):
  self.close_at=None;self.lift_at=None;self.grip_since=None;self.failure=None;self.events=[];self.phase='settle'
 def update(self,env,c,obs):
  t=env.data.time;obj=obs['bodies']['fork'];palm=obs['bodies']['right_hand_C_MC']
  error=float(np.linalg.norm(np.asarray(palm['position'])-c['palm_position']))
  if self.close_at is None and t>=2.5-1e-8 and error<.003 and np.linalg.norm(palm['linear_velocity_world'])<.02:
   self.close_at=t;self.events.append(dict(time=float(t),after='close',reason='Actual palm reached the neck; close opposing fingers together'))
  if self.close_at is None and t>5.:self.failure='Pickup palm did not reach the neck'
  if self.close_at is not None and self.lift_at is None:
   force=env.hand['right'].contacts(env.data,env.model.body('fork').id)[0];regions=contact_regions(env.model,obs)
   ready=t-self.close_at>=1.8-1e-8 and force['thumb']>=.6 and force['index']>=.8 and regions['robot_neck_contacts_only'] and error<.003 and np.linalg.norm(obj['linear_velocity_world'])<.02 and np.linalg.norm(obj['angular_velocity_world'])<.25
   self.grip_since=(self.grip_since if self.grip_since is not None else t) if ready else None
   if self.grip_since is not None and t-self.grip_since>=.12-1e-8:
    self.lift_at=t;self.events.append(dict(time=float(t),after='lift',reason='Opposing neck contact and stable object for 0.12 s',finger_force_n=force))
   if t-self.close_at>6.:self.failure='No stable opposing neck contact before lift'
  self.phase='settle' if t<.5 else ('approach' if self.close_at is None else ('close' if self.lift_at is None else ('lift' if t-self.lift_at<1.8-1e-8 else 'hold')))


def pickup_action(env,c,negative=False,obs=None):
 m,d=env.model,env.data;obj=m.body('fork').id;hand=env.hand['right'];target=c['closed_q']
 t=d.time;flow=getattr(env,'pickup_flow',None)
 if flow:
  flow.update(env,c,obs if obs is not None else env.observe());close=flow.close_at if flow.close_at is not None else float('inf');lift=flow.lift_at if flow.lift_at is not None else float('inf')
  thumb_clock=(t-close)/.8;index_clock=(t-close-.25)/.8;force_clock=(t-close-1.)/.8;thumb_force_clock=(t-close-.5)/.6
 else:
  lift=7.5;thumb_clock=(t-3.)/1.;index_clock=(t-4.3)/1.3;force_clock=(t-5.8)/1.;thumb_force_clock=(t-3.8)/.8
 pos=np.array(c['palm_position'])+np.array(c['approach_offset'])*(1-smooth((t-.5)/2.))+np.array([0,0,.12*smooth((t-lift)/1.8)])
 q=np.array(c['q']);q[:5]+=(np.array(target)[:5]-q[:5])*smooth(thumb_clock);q[5:]+=(np.array(target)[5:]-q[5:])*smooth(index_clock)
 if not negative:
  # Finite normal gripping effort through the actual joint actuators.
  # Position offsets represent J^T F / kp, not external/object forces.
  normal_effort=c.get('normal_effort_n',2.5)*smooth(force_clock)
  for finger,force_z in [('thumb',-max(normal_effort,1.5*smooth(thumb_force_clock))),('index',normal_effort)]:
   gid=m.geom('right_'+finger+'_elastomer').id;point=d.geom_xpos[gid].copy()
   contacts=[ct.pos.copy() for ct in d.contact if obj in m.geom_bodyid[[ct.geom1,ct.geom2]] and any(m.body(int(m.geom_bodyid[g])).name.startswith('right_'+finger+'_') for g in [ct.geom1,ct.geom2])]
   if contacts:point=np.mean(contacts,axis=0)
   jp=np.zeros((3,m.nv));jr=np.zeros((3,m.nv));mujoco.mj_jac(m,d,jp,jr,point,int(m.geom_bodyid[gid]))
   indices=hand.finger_ids[finger];dofs=m.jnt_dofadr[hand.jids[indices]];kp=m.actuator_gainprm[hand.aids[indices],0]
   normal=d.xmat[obj].reshape(3,3)@np.asarray(c.get('grasp_axis_local',[0,0,1.]));force=normal*force_z;force+=np.array([0,0,.3924])*smooth(force_clock) if finger=='index' else 0
   q[indices]+=(jp[:,dofs].T@force)/kp
 if negative:q=np.array(c['q'])
 action={'right':dict(position=pos.tolist(),quaternion_wxyz=c['palm_quaternion'],hand=q.tolist(),contact_guard=True)}
 return action

def prepare(candidate,index=0,negative=False,receiver_file=None,seconds=44.,planning=None,selection=None):
 out=ROOT/'demonstrations'/('fork_handover_'+time.strftime('%Y%m%d_%H%M%S')+'_'+str(time.time_ns()%1000000));out.mkdir()
 receiver_spec=json.loads(Path(receiver_file or ROOT/'configs/fork_receiver.json').read_text())
 c=json.loads(Path(candidate).read_text())[index]
 if planning is not None:
  from hri_benchmark.object_plan import resolve_inputs
  c,receiver_spec=resolve_inputs(json.loads(Path(candidate).read_text()),receiver_spec,planning,selection)
 tree=E.parse(BASE/'scene.xml');root=tree.getroot();world=root.find('worldbody');b=world.find("body[@name='fork']");old=np.fromstring(b.get('pos'),sep=' ');b.set('pos',numbers(c['position']))
 if 'object_quaternion' in c:b.set('quat',numbers(c['object_quaternion']))
 if receiver_spec.get('anatomical_arm'):
  # Rebuild only this actor from immutable source assets, retaining twist bones.
  for parent in (world,root.find('asset'),root.find('deformable')):
   if parent is not None:
    for item in list(parent):
     if item.get('name','').startswith('human_'):parent.remove(item)
  ReceivingHand(receiver_spec).add_to_scene(root)

 delta=np.array(c['position'])-old
 for g in world.findall('geom'):
  if g.get('name','').startswith('fixture_fork_rest_'):
   rest_pos=np.fromstring(g.get('pos'),sep=' ')+delta;rest_size=np.fromstring(g.get('size'),sep=' ');rest_pos[2]-=delta[2]/2;rest_size[2]+=delta[2]/2;g.set('pos',numbers(rest_pos));g.set('size',numbers(rest_size))
  if g.get('name','')=='fixture_fork_rest_0':
   p=np.fromstring(g.get('pos'),sep=' ');p[0]=c['position'][0]-.05;g.set('pos',numbers(p))
  if g.get('name','').startswith('fixture_target_pad_'):world.remove(g)
 if 'object_quaternion' in c:
  from scipy.spatial.transform import Rotation as R
  reset_R=R.from_quat(c['object_quaternion'],scalar_first=True).as_matrix()
  for g in world.findall('geom'):
   if g.get('name','').startswith('fixture_fork_rest_'):
    rp=np.fromstring(g.get('pos'),sep=' ');relative=rp-np.asarray(c['position']);g.set('pos',numbers(np.asarray(c['position'])+reset_R@relative));g.set('quat',numbers(c['object_quaternion']))
 for g in root.findall('.//geom'):
  if g.get('name','') in ('right_thumb_elastomer','right_index_elastomer','human_finger1-3.L_collision','human_finger2-3.L_collision'):g.set('condim','4')
 for g in root.findall('.//geom'):
  if g.get('name','') in ('human_finger1-3.L_collision','human_finger2-3.L_collision'):g.set('priority','1');g.set('solref','.005 1')
 root.find('option').set('impratio','10')
 if c.get('precision_contact'):
  # Fine-object contact: hard links and elastomer pads keep distinct compliance;
  # existing material friction is unchanged. Torsion uses the existing coefficient.
  for g in root.findall('.//geom'):
   name=g.get('name','')
   if name.startswith(('right_thumb','right_index')):
    g.set('condim','4');g.set('priority','1');g.set('solref','.02 1' if name.endswith('elastomer') else '.01 1')
   if name.startswith(('human_finger1-','human_finger2-')) and name.endswith('.L_collision'):
    g.set('condim','4');g.set('priority','1');g.set('solref','.005 1')
 receiving_pads=tuple(f'human_finger{f}-3.L_collision' for f in receiver_spec.get('grasp_fingers',[1,2]))
 for g in root.iter('geom'):
  if g.get('name','') in receiving_pads:g.set('condim','4');g.set('priority','1');g.set('solref','.005 1')
 if receiver_spec.get('pad_solref'):
  values=np.asarray(receiver_spec['pad_solref'],dtype=float)
  if values.shape!=(2,) or not np.isfinite(values).all() or not (.005<=values[0]<=.03 and .7<=values[1]<=2.):raise ValueError('Invalid human pad compliance')
  for g in root.findall('.//geom'):
   if g.get('name','') in receiving_pads:g.set('solref',numbers(values))
 if receiver_spec.get('all_pinch_contacts'):
  for g in root.findall('.//geom'):
   name=g.get('name','')
   if name.startswith(tuple(f'human_finger{f}-' for f in receiver_spec.get('grasp_fingers',[1,2]))) and name.endswith('.L_collision'):
    g.set('condim','4');g.set('priority','1');g.set('solref',numbers(receiver_spec.get('pad_solref',[.005,1.])))
 E.ElementTree(root).write(out/'scene.xml',encoding='unicode');mc=mujoco.MjModel.from_xml_path(str(out/'scene.xml'))
 target,cost=(c['closed_q'],0.);cfg=dict(environment={k:v for k,v in json.loads((BASE/'execution.json').read_text()).items() if k!='version'},candidate=c,closed_q=target,close_fit_cost=cost,negative=negative,controller=dict(normal_effort_n=c.get('normal_effort_n',2.5),index_weight_compensation_n=.3924,actuation='joint position offsets J^T F / kp; no external forces',contact_model='condim4 on thumb/index elastomer pads; friction coefficients unchanged'))
 cfg['contact_solver']=dict(cone='elliptic',impratio=10,noslip_iterations=0,human_pad_solref=receiver_spec.get('pad_solref',[.005,1.]),human_pad_priority=1,human_grasp_fingers=receiver_spec.get('grasp_fingers',[1,2]),human_contact_scope='all declared grasp-finger skin segments' if receiver_spec.get('all_pinch_contacts') else 'distal declared grasp-finger pads',material_friction='unchanged',calibration='local numerical parameters; uncalibrated to hardware')
 cfg['precision_contact']=dict(enabled=bool(c.get('precision_contact')),robot_hard_solref=[.01,1.],robot_elastomer_solref=[.02,1.],condim=4,friction='unchanged',calibration='Numerical development settings; uncalibrated to hardware')
 cfg['planning']=planning;cfg['selection']=selection;cfg['receiver']=receiver_spec;cfg['environment'].update(human_mode='independent',human_spec=None,audit=True);cfg['recording_budget_seconds']=float(seconds);(out/'execution.json').write_text(json.dumps(cfg,indent=2));(out/'source.py').write_bytes(Path(__file__).read_bytes());src=out/'source';src.mkdir()
 for p in (ROOT/'src/hri_benchmark').glob('*.py'):(src/p.name).write_bytes(p.read_bytes())
 for name in ('receiving_hand.py','full_fork_policy.py','release_hand.py','convex_clearance.py','coordinated_fork_search.py'):(out/name).write_bytes((ROOT/'scripts'/name).read_bytes())
 return out

def run(candidate,index=0,render=False,negative=False,receiver_file=None,seconds=44.,planning=None,selection=None,prepared=None):
 out=Path(prepared) if prepared else prepare(candidate,index,negative,receiver_file,seconds,planning,selection)
 cfg=json.loads((out/'execution.json').read_text());c=cfg['candidate'];cost=cfg['close_fit_cost'];negative=cfg['negative'];seconds=cfg['recording_budget_seconds']
 env=setup(out/'scene.xml',cfg);policy=FullForkPolicy(env,c,cfg.get('planning'));m,d=env.model,env.data;obj=m.body('fork').id;hand=env.hand['right'];initial=d.xpos[obj].copy();frames=[];rows=[];actions=[];measurements=[];audit=[];error=None
 reset_pen=min([ct.dist for ct in d.contact if obj in m.geom_bodyid[[ct.geom1,ct.geom2]]]+[0.]);forbidden_reset=[]
 for ct in d.contact:
  cats={env.geom_categories[ct.geom1],env.geom_categories[ct.geom2]}
  if 'robot' in cats and ('fixture' in cats or 'human' in cats) and ct.dist<-.0001:forbidden_reset.append([m.geom(ct.geom1).name,m.geom(ct.geom2).name,float(ct.dist)])
 initial_state=dict(qpos=d.qpos.copy(),qvel=d.qvel.copy(),ctrl=d.ctrl.copy(),mocap_pos=d.mocap_pos.copy(),mocap_quat=d.mocap_quat.copy())
 obsfile=gzip.open(out/'oracle_observations.jsonl.gz','wt',compresslevel=1);auditfile=gzip.open(out/'physics_audit.jsonl.gz','wt',compresslevel=1);r=mujoco.Renderer(m,width=640,height=480) if render else None;opt=mujoco.MjvOption();opt.geomgroup[3:5]=0;opt.sitegroup[:]=0
 try:
  for i in range(round(float(seconds)/env.control_dt)):
   t=d.time;obs=env.observe();action=pickup_action(env,c,negative,obs)
   phase='settle' if t<.5 else ('approach' if t<3. else ('close' if t<7.5 else ('lift' if t<9.3 else 'hold')))
   if env.pickup_flow:phase=env.pickup_flow.phase
   action,facts=policy.command(obs,action);phase=facts['phase'] if facts['phase']!='pickup' else phase;rows.append((t,d.qpos.copy(),d.qvel.copy(),d.ctrl.copy(),d.mocap_pos.copy(),d.mocap_quat.copy()));actions.append(action);obsfile.write(json.dumps(obs,separators=(',',':'))+'\n')
   force=hand.contacts(d,obj)[0];regions=contact_regions(m,obs);supported=any(obj in m.geom_bodyid[[ct.geom1,ct.geom2]] and 'fixture' in [env.geom_categories[ct.geom1],env.geom_categories[ct.geom2]] for ct in d.contact)
   measurements.append(dict(time=float(t),phase=phase,transfer=facts,lift_m=float(d.xpos[obj,2]-initial[2]),finger_force_n=force,external_support=supported,regions=regions,palm_error_m=float(np.linalg.norm(d.xpos[env.arm['right']['body']]-np.asarray(action['right']['position'])))))
   if r and i%5==0:
    r.update_scene(d,camera='hand_closeup',scene_option=opt);frames.append((r.render().copy(),phase,float(t)))
   env.step(action)
   for row in env.audit_rows:
    auditfile.write(json.dumps(row,separators=(',',':'))+'\n');audit.append({k:row[k] for k in ('human_robot_contact_pairs','robot_fixture_contact_pairs_excluding_floor','arm_speed_max','arm_acceleration_max','arm_jerk_max')})
   if policy.completed or policy.failure:break
 except Exception as ex:error=repr(ex)
 finally:
  obsfile.close();auditfile.close()
  if r:r.close()
 with h5py.File(out/'trajectory.h5','w') as f:
  for j,k in enumerate(['time','qpos','qvel','ctrl_before_command','mocap_pos','mocap_quat']):f[k]=np.array([row[j] for row in rows])
  for k,v in initial_state.items():f['initial_'+k]=v
  for k in ['qpos','qvel','ctrl','mocap_pos','mocap_quat','time']:f['terminal_'+k]=getattr(d,k)
 (out/'human_inputs.json').write_text(json.dumps(policy.human_inputs));(out/'events.json').write_text(json.dumps(policy.events,indent=2));(out/'actions.json').write_text(json.dumps(actions));(out/'measurements.json').write_text(json.dumps(measurements,indent=2));(out/'metadata.json').write_text(json.dumps(env.schema,indent=2));(out/'terminal_oracle.json').write_text(json.dumps(env.observe(),indent=2))
 pickup_end=next((e['time'] for e in policy.events if e['after']=='present_handle'),float('inf'))
 pickup_start=pickup_end if c.get('pickup_flow') else pickup_end-2.
 hold=[a for a in measurements if pickup_start-1e-7<=a['time']<pickup_start+2.-1e-7];retained=bool(len(hold)>=100 and all(a['lift_m']>.10 and not a['external_support'] and a['finger_force_n']['thumb']>.05 and a['finger_force_n']['index']>.05 and a['regions']['robot_neck_contacts_only'] for a in hold))
 metrics={k:max(a[k] for a in audit) for k in ['arm_speed_max','arm_acceleration_max','arm_jerk_max']} if audit else {}
 human_contacts=sum(a['human_robot_contact_pairs'] for a in audit);fixture_contacts=sum(a['robot_fixture_contact_pairs_excluding_floor'] for a in audit)
 valid=reset_pen>=-1e-6 and not forbidden_reset
 report=dict(track='G1_W01_fork_handover',exception=error,physical_pickup=bool(valid and retained and not error and not human_contacts and not fixture_contacts),physical_handover_success=False,full_HRI_success=False,human_review='pending',object_attachment=False,negative_control=negative,initial_fork_penetration_m=float(reset_pen),forbidden_reset_contacts=forbidden_reset,reset_valid=valid,minimum_hold_lift_m=min((a['lift_m'] for a in hold),default=0),neck_grip_retained=retained,human_robot_contact_pairs=human_contacts,robot_fixture_contact_pairs=fixture_contacts,motion_metrics=metrics,close_fit_cost=cost,model_sha256=hashlib.sha256((out/'scene.xml').read_bytes()).hexdigest(),source_sha256=hashlib.sha256((out/'source.py').read_bytes()).hexdigest(),presentation=dict(description='G1 approaches a fork on two rests from directly above with an open thumb-index aperture, closes thumb and index near the neck, then attempts a 12 cm lift and hold.',robot='Right G1 arm executes approach, closure, lift and hold. Other fingers are curled for counter clearance.',human='Reaches and holds separately; does not receive the fork in this clip.',object='Free fork on physical rests; no sticky fingertips or attachments.',outcome='Pending measurement review.'))
 report['physical_handover_success']=bool(policy.completed and not human_contacts and not fixture_contacts and not error);report['full_HRI_success']=report['physical_handover_success'];report['failure']=policy.failure;report['terminal_phase']=policy.phase
 report['presentation']=dict(description='Recorded top-down fork pickup and attempted handle-first robot-to-human transfer.',robot='Acquires the neck, lifts, presents the handle, and releases only after measured human support.',human='MakeHuman articulated receiver aligns with the observed fork and closes around its handle.',object='Free fork with ordinary contact friction; no adhesion, attachments or object pose overrides.',outcome='Complete transfer and retreat recorded; independent checks pending.' if policy.completed else policy.failure or 'Sequence unfinished.')
 report['duration_s']=float(d.time);report['manual_H2_02_complete']=False;report['scope']='User-requested fork delivery; tool return/reset excluded'
 report['pickup_events']=env.pickup_flow.events if env.pickup_flow else []
 report['retreat_plan']=getattr(policy,'retreat_fit',None)
 report['release_plan']=getattr(policy,'release_fit',None)
 report['controller_module_sha256']={n:hashlib.sha256((out/n).read_bytes()).hexdigest() for n in ('receiving_hand.py','full_fork_policy.py','release_hand.py','convex_clearance.py','coordinated_fork_search.py')}
 report['presentation']['outcome']=('Complete pickup, handle transfer, release and retreat recorded; independent checks pending.' if policy.completed else ('Pickup retained. ' if retained else 'Pickup incomplete. ')+(policy.failure or 'Transfer is unfinished.'))
 (out/'report.json').write_text(json.dumps(report,indent=2))
 if frames:
  from PIL import Image,ImageDraw
  images=[]
  for frame,phase,t in frames:
   im=Image.fromarray(frame);draw=ImageDraw.Draw(im);draw.rectangle((0,0,640,39),fill='#132d35');draw.text((10,5),f'FORK TRANSFER | {phase.upper()} | t={t:.2f}s',fill='white');draw.text((10,22),'Recorded physical sequence | outcome in independent checks',fill='white');images.append(im)
  images[0].save(out/'preview.gif',save_all=True,append_images=images[1:],duration=100,loop=0);images[0].save(out/'initial.png');images[-1].save(out/'hold.png')
 print(json.dumps(dict(path=str(out),**report),indent=2),flush=True);return out

def replay(out):
 out=Path(out);cfg=json.loads((out/'execution.json').read_text());cfg['environment']['audit']=False;env=setup(out/'scene.xml',cfg);actions=json.loads((out/'actions.json').read_text());human_inputs=json.loads((out/'human_inputs.json').read_text());errors={k:0. for k in ['qpos','qvel','mocap_pos','mocap_quat','time']}
 with h5py.File(out/'trajectory.h5') as f:
  for i,a in enumerate(actions):
   for k in errors:errors[k]=max(errors[k],float(np.max(np.abs(f[k][i]-getattr(env.data,k)))))
   env.human.set_inputs(env.model,env.data,human_inputs[i]);env.step(a)
  for k in errors:errors[k]=max(errors[k],float(np.max(np.abs(f['terminal_'+k][()]-getattr(env.data,k)))))
 result=dict(passed=all(v<1e-8 for v in errors.values()),maximum_errors=errors,steps=len(actions));(out/'replay.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--candidate-file',default=str(ROOT/'configs/fork_topdown_candidates.json'));p.add_argument('--index',type=int,default=0);p.add_argument('--render',action='store_true');p.add_argument('--negative',action='store_true');p.add_argument('--replay');p.add_argument('--receiver-file');p.add_argument('--seconds',type=float,default=44.);a=p.parse_args()
 replay(a.replay) if a.replay else run(a.candidate_file,a.index,a.render,a.negative,a.receiver_file,a.seconds)
