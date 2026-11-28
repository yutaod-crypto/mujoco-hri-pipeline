"""G1/W01 free-fork approach, close, lift and hold. No object attachment."""
import argparse,gzip,hashlib,json,time,xml.etree.ElementTree as E
from pathlib import Path
import numpy as np,mujoco,h5py
from scipy.optimize import least_squares
from hri_benchmark.scene import ROOT,numbers
from hri_benchmark.workcell_env import WorkcellEnv
from hri_benchmark.observations import observe,cameras
from hri_benchmark.fork import contact_regions

BASE=ROOT/'assets/generated/templates/fork_base'
def setup(xml,config):
 env=WorkcellEnv(xml,**config['environment']);m,d=env.model,env.data;arm=env.arm['right'];h=env.hand['right'];c=config['candidate']
 d.qpos[arm['qa']]=c['arm_q'];mujoco.mj_forward(m,d)
 goal=np.array(c['palm_position'])+c['approach_offset']
 d.qpos[arm['qa']]=env.ik('right',goal,c['palm_quaternion']);d.qpos[h.qa]=c['q']
 d.ctrl[arm['aids']]=d.qpos[arm['qa']];d.ctrl[h.aids]=d.qpos[h.qa]
 env.arm_commands['right']=d.ctrl[arm['aids']].copy();env.arm_velocity['right'][:]=0;env.ik_reference_targets['right']=env.arm_commands['right'].copy();env.orientation['right']=np.array(c['palm_quaternion']);h.command=d.qpos[h.qa].copy();h.velocity[:]=0
 mujoco.mj_forward(m,d);env.last_palm=np.array([d.xpos[a['body']].copy() for a in env.arm.values()]);env.last_ctrl=d.ctrl.copy();env.previous=None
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

def run(candidate,index=0,render=False,negative=False):
 out=ROOT/'demonstrations'/('fork_topdown_'+time.strftime('%Y%m%d_%H%M%S')+'_'+str(time.time_ns()%1000000));out.mkdir()
 c=json.loads(Path(candidate).read_text())[index];tree=E.parse(BASE/'scene.xml');root=tree.getroot();world=root.find('worldbody');b=world.find("body[@name='fork']");old=np.fromstring(b.get('pos'),sep=' ');b.set('pos',numbers(c['position']))
 delta=np.array(c['position'])-old
 for g in world.findall('geom'):
  if g.get('name','').startswith('fixture_fork_rest_'):
   rest_pos=np.fromstring(g.get('pos'),sep=' ')+delta;rest_size=np.fromstring(g.get('size'),sep=' ');rest_pos[2]-=delta[2]/2;rest_size[2]+=delta[2]/2;g.set('pos',numbers(rest_pos));g.set('size',numbers(rest_size))
  if g.get('name','')=='fixture_fork_rest_0':
   p=np.fromstring(g.get('pos'),sep=' ');p[0]=c['position'][0]-.05;g.set('pos',numbers(p))
  if g.get('name','').startswith('fixture_target_pad_'):world.remove(g)
 for g in root.findall('.//geom'):
  if g.get('name','') in ('right_thumb_elastomer','right_index_elastomer'):g.set('condim','4')
 if c.get('precision_contact'):
  # Fine-object contact: hard links and elastomer pads keep distinct compliance;
  # existing material friction is unchanged. Torsion uses the existing coefficient.
  for g in root.findall('.//geom'):
   name=g.get('name','')
   if name.startswith(('right_thumb','right_index')):
    g.set('condim','4');g.set('priority','1');g.set('solref','.02 1' if name.endswith('elastomer') else '.01 1')
   if name.startswith(('human_finger1-','human_finger2-')) and name.endswith('.L_collision'):
    g.set('condim','4');g.set('priority','1');g.set('solref','.005 1')
 E.ElementTree(root).write(out/'scene.xml',encoding='unicode');mc=mujoco.MjModel.from_xml_path(str(out/'scene.xml'))
 target,cost=(c['closed_q'],0.);cfg=dict(environment={k:v for k,v in json.loads((BASE/'execution.json').read_text()).items() if k!='version'},candidate=c,closed_q=target,close_fit_cost=cost,negative=negative,controller=dict(normal_effort_n=c.get('normal_effort_n',2.5),index_weight_compensation_n=.3924,actuation='joint position offsets J^T F / kp; no external forces',contact_model='condim4 on thumb/index elastomer pads; friction coefficients unchanged'))
 cfg['precision_contact']=dict(enabled=bool(c.get('precision_contact')),robot_hard_solref=[.01,1.],robot_elastomer_solref=[.02,1.],condim=4,friction='unchanged',calibration='Numerical development settings; uncalibrated to hardware')
 cfg['environment']['audit']=True;(out/'execution.json').write_text(json.dumps(cfg,indent=2));(out/'source.py').write_bytes(Path(__file__).read_bytes());src=out/'source';src.mkdir()
 for p in (ROOT/'src/hri_benchmark').glob('*.py'):(src/p.name).write_bytes(p.read_bytes())
 env=setup(out/'scene.xml',cfg);m,d=env.model,env.data;obj=m.body('fork').id;hand=env.hand['right'];initial=d.xpos[obj].copy();frames=[];rows=[];actions=[];measurements=[];audit=[];error=None
 reset_pen=min([ct.dist for ct in d.contact if obj in m.geom_bodyid[[ct.geom1,ct.geom2]]]+[0.]);forbidden_reset=[]
 for ct in d.contact:
  cats={env.geom_categories[ct.geom1],env.geom_categories[ct.geom2]}
  if 'robot' in cats and ('fixture' in cats or 'human' in cats) and ct.dist<-.0001:forbidden_reset.append([m.geom(ct.geom1).name,m.geom(ct.geom2).name,float(ct.dist)])
 initial_state=dict(qpos=d.qpos.copy(),qvel=d.qvel.copy(),ctrl=d.ctrl.copy(),mocap_pos=d.mocap_pos.copy(),mocap_quat=d.mocap_quat.copy())
 obsfile=gzip.open(out/'oracle_observations.jsonl.gz','wt',compresslevel=1);auditfile=gzip.open(out/'physics_audit.jsonl.gz','wt',compresslevel=1);r=mujoco.Renderer(m,width=640,height=480) if render else None;opt=mujoco.MjvOption();opt.geomgroup[3:5]=0;opt.sitegroup[:]=0
 try:
  for i in range(650):
   t=d.time;pos=np.array(c['palm_position'])+np.array(c['approach_offset'])*(1-smooth((t-.5)/2.))+np.array([0,0,.12*smooth((t-7.5)/1.8)])
   phase='settle' if t<.5 else ('approach' if t<3. else ('close' if t<7.5 else ('lift' if t<9.3 else 'hold')))
   q=np.array(c['q']);q[:5]+=(np.array(target)[:5]-q[:5])*smooth((t-3.)/1.0);q[5:]+=(np.array(target)[5:]-q[5:])*smooth((t-4.3)/1.3)
   if not negative:
    # Finite normal gripping effort through the actual joint actuators.
    # Position offsets represent J^T F / kp, not external/object forces.
    normal_effort=c.get('normal_effort_n',2.5)*smooth((t-5.8)/1.0)
    for finger,force_z in [('thumb',-max(normal_effort,1.5*smooth((t-3.8)/.8))),('index',normal_effort)]:
     gid=m.geom('right_'+finger+'_elastomer').id;point=d.geom_xpos[gid].copy()
     contacts=[ct.pos.copy() for ct in d.contact if obj in m.geom_bodyid[[ct.geom1,ct.geom2]] and any(m.body(int(m.geom_bodyid[g])).name.startswith('right_'+finger+'_') for g in [ct.geom1,ct.geom2])]
     if contacts:point=np.mean(contacts,axis=0)
     jp=np.zeros((3,m.nv));jr=np.zeros((3,m.nv));mujoco.mj_jac(m,d,jp,jr,point,int(m.geom_bodyid[gid]))
     indices=hand.finger_ids[finger];dofs=m.jnt_dofadr[hand.jids[indices]];kp=m.actuator_gainprm[hand.aids[indices],0]
     normal=d.xmat[obj].reshape(3,3)@np.asarray(c.get('grasp_axis_local',[0,0,1.]));force=normal*force_z;force+=np.array([0,0,.3924])*smooth((t-5.8)/1.0) if finger=='index' else 0
     q[indices]+=(jp[:,dofs].T@force)/kp
   if negative:q=np.array(c['q'])
   action={'right':dict(position=pos.tolist(),quaternion_wxyz=c['palm_quaternion'],hand=q.tolist(),contact_guard=True)}
   obs=env.observe();rows.append((t,d.qpos.copy(),d.qvel.copy(),d.ctrl.copy(),d.mocap_pos.copy(),d.mocap_quat.copy()));actions.append(action);obsfile.write(json.dumps(obs,separators=(',',':'))+'\n')
   force=hand.contacts(d,obj)[0];regions=contact_regions(m,obs);supported=any(obj in m.geom_bodyid[[ct.geom1,ct.geom2]] and 'fixture' in [env.geom_categories[ct.geom1],env.geom_categories[ct.geom2]] for ct in d.contact)
   measurements.append(dict(time=float(t),phase=phase,lift_m=float(d.xpos[obj,2]-initial[2]),finger_force_n=force,external_support=supported,regions=regions,palm_error_m=float(np.linalg.norm(d.xpos[env.arm['right']['body']]-pos))))
   if r and i%5==0:
    r.update_scene(d,camera='hand_closeup',scene_option=opt);frames.append((r.render().copy(),phase,float(t)))
   env.step(action)
   for row in env.audit_rows:
    auditfile.write(json.dumps(row,separators=(',',':'))+'\n');audit.append({k:row[k] for k in ('human_robot_contact_pairs','robot_fixture_contact_pairs_excluding_floor','arm_speed_max','arm_acceleration_max','arm_jerk_max')})
 except Exception as ex:error=repr(ex)
 finally:
  obsfile.close();auditfile.close()
  if r:r.close()
 with h5py.File(out/'trajectory.h5','w') as f:
  for j,k in enumerate(['time','qpos','qvel','ctrl_before_command','mocap_pos','mocap_quat']):f[k]=np.array([row[j] for row in rows])
  for k,v in initial_state.items():f['initial_'+k]=v
  for k in ['qpos','qvel','ctrl','mocap_pos','mocap_quat','time']:f['terminal_'+k]=getattr(d,k)
 (out/'actions.json').write_text(json.dumps(actions));(out/'measurements.json').write_text(json.dumps(measurements,indent=2));(out/'metadata.json').write_text(json.dumps(env.schema,indent=2));(out/'terminal_oracle.json').write_text(json.dumps(env.observe(),indent=2))
 hold=[a for a in measurements if a['time']>=11.];retained=bool(hold and all(a['lift_m']>.10 and not a['external_support'] and a['finger_force_n']['thumb']>.05 and a['finger_force_n']['index']>.05 and a['regions']['robot_neck_contacts_only'] for a in hold))
 metrics={k:max(a[k] for a in audit) for k in ['arm_speed_max','arm_acceleration_max','arm_jerk_max']} if audit else {}
 human_contacts=sum(a['human_robot_contact_pairs'] for a in audit);fixture_contacts=sum(a['robot_fixture_contact_pairs_excluding_floor'] for a in audit)
 valid=reset_pen>=-1e-6 and not forbidden_reset
 report=dict(track='G1_W01_fork_pickup',exception=error,physical_pickup=bool(valid and retained and not error and not human_contacts and not fixture_contacts),physical_handover_success=False,full_HRI_success=False,human_review='pending',object_attachment=False,negative_control=negative,initial_fork_penetration_m=float(reset_pen),forbidden_reset_contacts=forbidden_reset,reset_valid=valid,minimum_hold_lift_m=min((a['lift_m'] for a in hold),default=0),neck_grip_retained=retained,human_robot_contact_pairs=human_contacts,robot_fixture_contact_pairs=fixture_contacts,motion_metrics=metrics,close_fit_cost=cost,model_sha256=hashlib.sha256((out/'scene.xml').read_bytes()).hexdigest(),source_sha256=hashlib.sha256((out/'source.py').read_bytes()).hexdigest(),presentation=dict(description='G1 approaches a fork on two rests from directly above with an open thumb-index aperture, closes thumb and index near the neck, then attempts a 12 cm lift and hold.',robot='Right G1 arm executes approach, closure, lift and hold. Other fingers are curled for counter clearance.',human='Reaches and holds separately; does not receive the fork in this clip.',object='Free fork on physical rests; no sticky fingertips or attachments.',outcome='Pending measurement review.'))
 report['presentation']['outcome']=('Fork retained by opposing neck contacts during the unsupported hold.' if report['physical_pickup'] else 'Pickup incomplete: inspect the lift/hold and contact measurements. No successful pickup claimed.')
 (out/'report.json').write_text(json.dumps(report,indent=2))
 if frames:
  from PIL import Image,ImageDraw
  images=[]
  for frame,phase,t in frames:
   im=Image.fromarray(frame);draw=ImageDraw.Draw(im);draw.rectangle((0,0,640,39),fill='#132d35');draw.text((10,5),f'FORK PICKUP ATTEMPT | {phase.upper()} | t={t:.2f}s',fill='white');draw.text((10,22),'G1 + W01 | human takeover not attempted | free object',fill='white');images.append(im)
  images[0].save(out/'preview.gif',save_all=True,append_images=images[1:],duration=100,loop=0);images[0].save(out/'initial.png');images[-1].save(out/'hold.png')
 print(json.dumps(dict(path=str(out),**report),indent=2),flush=True);return out

def replay(out):
 out=Path(out);cfg=json.loads((out/'execution.json').read_text());cfg['environment']['audit']=False;env=setup(out/'scene.xml',cfg);actions=json.loads((out/'actions.json').read_text());errors={k:0. for k in ['qpos','qvel','mocap_pos','mocap_quat','time']}
 with h5py.File(out/'trajectory.h5') as f:
  for i,a in enumerate(actions):
   for k in errors:errors[k]=max(errors[k],float(np.max(np.abs(f[k][i]-getattr(env.data,k)))))
   env.step(a)
  for k in errors:errors[k]=max(errors[k],float(np.max(np.abs(f['terminal_'+k][()]-getattr(env.data,k)))))
 result=dict(passed=all(v<1e-8 for v in errors.values()),maximum_errors=errors,steps=len(actions));(out/'replay.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--candidate-file',default=str(ROOT/'configs/fork_topdown_candidates.json'));p.add_argument('--index',type=int,default=0);p.add_argument('--render',action='store_true');p.add_argument('--negative',action='store_true');p.add_argument('--replay');a=p.parse_args()
 replay(a.replay) if a.replay else run(a.candidate_file,a.index,a.render,a.negative)
