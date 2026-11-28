"""Actuator-only H1-03 manipulation practice, with all-attempt physical evidence.

Component resets are explicit. No task-object poses are written after reset.
Full selective clearing requires a separate event-conditioned task graph.
"""
from pathlib import Path
import gzip,hashlib,json,time,shutil
import h5py,mujoco,numpy as np
from .dining_env import DiningEnv,DESTINATIONS
from .dining_scene import DiningHumans,OBJECTS,smooth
from .scene import ROOT

class PracticeEnv(DiningEnv):
    def __init__(self,*args,target,**kwargs):
        super().__init__(*args,**kwargs)
        self.target=target;self.object_id=self.model.body('dish_'+target).id
        self.object_ids={n:self.model.body('dish_'+n).id for n in OBJECTS}
        self.initial_positions={n:self.data.xpos[b].copy() for n,b in self.object_ids.items()}

    def measurement(self):
        m,d=self.model,self.data;b=self.object_id
        contacts=[];forbidden=[]
        for i,c in enumerate(d.contact):
            gids=[int(c.geom1),int(c.geom2)];bids=m.geom_bodyid[gids];cats=[self.geom_categories[g] for g in gids]
            if b not in bids and 'robot' not in cats:continue
            names=[m.geom(g).name or '' for g in gids];bodies=[m.body(int(b)).name or 'world' for b in bids]
            wrench=np.zeros(6);mujoco.mj_contactForce(m,d,i,wrench)
            if b in bids:
                other=1-list(bids).index(b);name=bodies[other]
                if wrench[0]>0:contacts.append(dict(other_body=name,other_geom=names[other],normal_force_n=float(wrench[0]),position_world=c.pos.tolist(),fixture=cats[other]=='fixture' or names[other]=='floor'))
            if 'robot' in cats and ('human' in cats or 'fixture' in cats and 'floor' not in names):
                if wrench[0]>.01 or c.dist<-.0001:forbidden.append(dict(geoms=names,normal_force_n=float(wrench[0]),penetration_m=max(0.,-float(c.dist))))
            if 'robot' in cats and any(x.startswith('utensil_') for x in bodies) and wrench[0]>.01:
                forbidden.append(dict(geoms=names,normal_force_n=float(wrench[0]),penetration_m=max(0.,-float(c.dist))))
        from .h103_contact_summary import aggregate_contacts
        contacts,supports,fingers=aggregate_contacts(contacts)
        velocity=np.zeros(6);mujoco.mj_objectVelocity(m,d,mujoco.mjtObj.mjOBJ_BODY,b,velocity,0)
        return dict(position=d.xpos[b].tolist(),quaternion_wxyz=d.xquat[b].tolist(),linear_speed_m_s=float(np.linalg.norm(velocity[3:])),angular_speed_rad_s=float(np.linalg.norm(velocity[:3])),lift_m=float(d.xpos[b,2]-self.initial_positions[self.target][2]),tilt_deg=float(np.rad2deg(np.arccos(np.clip(d.xmat[b].reshape(3,3)[2,2],-1,1)))),finger_force_n=fingers,support_geoms=supports,contacts=contacts,forbidden_contacts=forbidden,protected_displacement_m=float(max(np.linalg.norm(d.xpos[b]-self.initial_positions[n]) for n,b in self.object_ids.items() if n.startswith('active_'))))

    def _audit_substep(self,contact_time):
        super()._audit_substep(contact_time)
        self.audit_rows[-1]['target_measurement']=self.measurement()


def initialize(env,candidate,case):
    """Declare a practice reset, including parked cup for a plate component."""
    m,d=env.model,env.data;a=env.arm['right'];h=env.hand['right']
    if case['kind']=='plate':
        q=m.joint('dish_returned_cup_free').qposadr[0];d.qpos[q:q+3]=[.15,-.53,.761]
    offset=np.asarray(case.get('object_offset',[0,0,0]),float)
    b=m.body('dish_returned_'+case['kind']).id;q=m.jnt_qposadr[m.body_jntadr[b]];d.qpos[q:q+3]+=offset
    palm=np.asarray(candidate.get('open_palm',candidate['palm']))+offset+[0,0,.10]
    d.qpos[a['qa']]=candidate['arm_q'];mujoco.mj_forward(m,d);d.qpos[a['qa']]=env.ik('right',palm,candidate['quaternion_wxyz']);d.qpos[h.qa]=h.clip(candidate['open'])
    d.ctrl[:]=d.qpos[m.jnt_qposadr[m.actuator_trnid[:,0]]]
    for side,arm in env.arm.items():
        env.arm_commands[side]=d.ctrl[arm['aids']].copy();env.ik_reference_targets[side]=env.arm_commands[side].copy();env.arm_velocity[side][:]=0
        env.hand[side].command=d.qpos[env.hand[side].qa].copy();env.hand[side].velocity[:]=0
    env.orientation['right']=np.asarray(candidate['quaternion_wxyz']);mujoco.mj_forward(m,d);env.previous=None
    env.initial_positions={n:d.xpos[b].copy() for n,b in env.object_ids.items()}
    env.last_palm=np.array([d.xpos[arm['body']].copy() for arm in env.arm.values()]);env.last_ctrl=d.ctrl.copy()
    return palm


from .h103_control import action


def run(candidate,case=None,out=None,effort=4.,controller=None):
    case=case or dict(id='nominal',kind=candidate['kind'],place=False)
    out=Path(out) if out else ROOT/'demonstrations'/f'h103_action_{time.time_ns()}'
    out.mkdir(parents=True,exist_ok=False);shutil.copy2(ROOT/'evaluations/h103_scene/scene.xml',out/'scene.xml')
    env=PracticeEnv(out/'scene.xml',human=DiningHumans(),ready_reset=False,profile='faster',interpolate_ik=True,audit=True,target='returned_'+case['kind']);m,d=env.model,env.data
    initial_palm=initialize(env,candidate,case)
    spec=dict(task_id='H1-03',scope='robot_manipulation_component',full_task_success=False,candidate=candidate,case=case,effort_n=effort,object_attachments=False,incidental_human_utensils='attached_context',reset_note='Right hand starts at the declared open pregrasp. Plate component starts after an explicitly staged cup clearance; this is not a demonstrated cup transfer.',human_review='pending')
    (out/'execution.json').write_text(json.dumps(spec,indent=2)+'\n')
    (out/'metadata.json').write_text(json.dumps(env.schema,indent=2)+'\n')
    hashes={}
    for source in sorted((ROOT/'src/hri_benchmark').glob('*.py')):
        rel=source.relative_to(ROOT);target=out/'source'/rel;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,target);hashes[str(rel)]=hashlib.sha256(source.read_bytes()).hexdigest()
    (out/'source_sha256.json').write_text(json.dumps(hashes,indent=2)+'\n')
    rows=[];actions=[];measurements=[];audits=[];error=None;initial_measurement=env.measurement()
    reset_penetrations=[dict(geoms=[m.geom(c.geom1).name,m.geom(c.geom2).name],distance_m=float(c.dist)) for c in d.contact if c.dist<-.0005 and env.object_id in m.geom_bodyid[[c.geom1,c.geom2]]]
    steps=750 if case.get('place') else 340
    controller=controller or action
    print('START',out,flush=True)
    with gzip.open(out/'physics_audit.jsonl.gz','wt') as log,gzip.open(out/'oracle.jsonl.gz','wt') as oracle:
        try:
            for i in range(steps):
                t=float(d.time);oracle.write(json.dumps(env.observe(),separators=(',',':'))+'\n')
                before={k:getattr(d,k).copy() for k in ('qpos','qvel','ctrl','mocap_pos','mocap_quat')}
                cmd,phase=controller(env,candidate,t,case,effort)
                if d.time!=t or any(not np.array_equal(getattr(d,k),v) for k,v in before.items()):raise ValueError('Candidate mutated simulator state; only returned actuator commands are allowed')
                rows.append([t,d.qpos.copy(),d.qvel.copy(),d.ctrl.copy(),d.mocap_pos.copy(),d.mocap_quat.copy()]);actions.append(cmd)
                measure=env.measurement();measure.update(time=t,phase=phase,palm_error_m=float(np.linalg.norm(d.xpos[env.arm['right']['body']]-cmd['right']['position'])));measurements.append(measure)
                env.step(cmd)
                for row in env.audit_rows:
                    row['phase']=phase;log.write(json.dumps(row,separators=(',',':'))+'\n');audits.append(row)
                if i%50==0:print(json.dumps(dict(time=float(d.time),phase=phase,lift_m=measure['lift_m'],tilt_deg=measure['tilt_deg'],forces=measure['finger_force_n'],forbidden=len(measure['forbidden_contacts']))),flush=True)
        except Exception as exc:error=repr(exc)
    with h5py.File(out/'trajectory.h5','w') as f:
        for i,k in enumerate(('time','qpos','qvel','ctrl_before_command','mocap_pos','mocap_quat')):f[k]=np.array([r[i] for r in rows])
        for k in ('time','qpos','qvel','ctrl','mocap_pos','mocap_quat'):f['terminal_'+k]=getattr(d,k)
    (out/'actions.json').write_text(json.dumps(actions,separators=(',',':')));(out/'measurements.json').write_text(json.dumps(measurements,separators=(',',':')))
    from .h103_evaluation import evaluate
    report=evaluate(out,exception=error)
    print('RESULT',out,json.dumps(report),flush=True);return out,report


def replay(out):
    """Reconstruct the declared reset, then replay commands in a fresh simulator."""
    out=Path(out);spec=json.loads((out/'execution.json').read_text())
    env=PracticeEnv(out/'scene.xml',human=DiningHumans(),ready_reset=False,profile='faster',interpolate_ik=True,audit=False,target='returned_'+spec['case']['kind'])
    initialize(env,spec['candidate'],spec['case']);commands=json.loads((out/'actions.json').read_text())
    maxima={k:0. for k in ('qpos','qvel','ctrl','mocap_pos','mocap_quat')}
    with h5py.File(out/'trajectory.h5') as f:
        for i,command in enumerate(commands):
            for k in maxima:
                key='ctrl_before_command' if k=='ctrl' else k
                maxima[k]=max(maxima[k],float(np.max(np.abs(getattr(env.data,k)-f[key][i]))))
            if abs(env.data.time-f['time'][i])>1e-9:raise ValueError('Replay clock mismatch')
            env.step(command)
        for k in maxima:maxima[k]=max(maxima[k],float(np.max(np.abs(getattr(env.data,k)-f['terminal_'+k][()]))))
    result=dict(passed=max(maxima.values())<1e-9,maximum_error_by_field=maxima,duration_s=float(env.data.time),method='Fresh declared reset and issued command replay; no state playback',artifact_sha256={n:hashlib.sha256((out/n).read_bytes()).hexdigest() for n in ('scene.xml','trajectory.h5','actions.json')})
    (out/'replay_report.json').write_text(json.dumps(result,indent=2)+'\n');return result
