"""Experimental checkpoint/from-reset floating plate execution.

Reference archives are geometric proposals; only motor commands advance the robot.
No object state, attachment, model friction, or effort limits are changed.
"""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import shutil
from types import SimpleNamespace

import h5py
import mujoco
import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from hri_benchmark.floating_base import DoubleSupportController, robot_bodies, joint_friction_forces, measured_object_load
from hri_benchmark.floating_hand import FloatingHandServo
from hri_benchmark.floating_reference import reanchor_suffix, reference_derivatives, reference_rate_check
from hri_benchmark.bimanual_plate import measure, bilateral_support, receiver_support_ready
from hri_benchmark.swept_workspace import SweptHumanClearance, combine_access
from hri_benchmark.workspace_occupancy import HumanWorkspace, ClearanceGate
from hri_benchmark.h103_shared_workspace import SharedDiningHumans
from hri_benchmark.joint_roles import fit_pose_frame
from hri_benchmark.convex_clearance import ConvexClearance
from hri_benchmark.contact_contract import object_contact_violations
from hri_benchmark.pose_contract import lowered_points
from hri_benchmark.arm_posture import elbow_geometry


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class Recorder:
    def __init__(self, out, model):
        self.file = h5py.File(out/'trajectory.h5', 'w'); self.buffer = []
        self.audit = gzip.open(out/'physics.jsonl.gz', 'wt'); self.count = 0
        shapes = dict(time=(), qpos=(model.nq,), qvel=(model.nv,), ctrl=(model.nu,),
                      mocap_pos=(model.nmocap,3), mocap_quat=(model.nmocap,4), phase=())
        for key, shape in shapes.items():
            self.file.create_dataset(key, shape=(0,*shape), maxshape=(None,*shape),
                chunks=(100,*shape), compression='gzip', compression_opts=1,
                dtype='S32' if key=='phase' else 'f8')

    def before_step(self, data, ctrl, phase):
        self.buffer.append(dict(time=float(data.time), qpos=data.qpos.copy(), qvel=data.qvel.copy(),
            ctrl=ctrl.copy(), mocap_pos=data.mocap_pos.copy(), mocap_quat=data.mocap_quat.copy(), phase=phase))
        if len(self.buffer)>=100: self.flush()

    def flush(self):
        if not self.buffer:return
        for key in self.buffer[0]:
            ds=self.file[key]; ds.resize(self.count+len(self.buffer),axis=0)
            ds[self.count:]=np.asarray([r[key] for r in self.buffer],dtype='S32' if key=='phase' else float)
        self.count+=len(self.buffer); self.buffer=[]; self.file.flush()

    def after_step(self, record):
        self.audit.write(json.dumps(record,separators=(',',':'))+'\n')

    def close(self, data):
        self.flush()
        for key in ('qpos','qvel'):self.file['terminal_'+key]=getattr(data,key)
        self.file['terminal_time']=data.time; self.file.close(); self.audit.close()


def run(args):
    p=Path(args.study); reference=Path(args.reference); out=p/args.name
    phases=json.loads((reference/'phases.json').read_text())
    # Explicitly bind the admitted manifest and each numeric proposal.
    admission=json.loads((reference/'admission.json').read_text())
    if not admission['geometry_passed'] or admission['scene_sha256']!=sha(p/'scene.xml'):
        raise ValueError('Missing/stale geometry admission')
    for name,digest in admission['files'].items():
        if sha(reference/name)!=digest:raise ValueError('Stale reference '+name)
    m=mujoco.MjModel.from_xml_path(str(p/'scene.xml'))
    arm_dofs=[int(m.joint(s+'_'+j+'_joint').dofadr[0]) for s in ('left','right') for j in
              ('shoulder_pitch','shoulder_roll','shoulder_yaw','elbow','wrist_roll','wrist_pitch','wrist_yaw')]
    rate_limits=dict.fromkeys(arm_dofs,3.)
    # Reject bad timing anywhere in the proposal before spending physics or a trial.
    for phase in phases:
        with np.load(reference/(phase['name']+'.npz')) as z:
            rate=reference_rate_check(m,z['time'],z['qpos'],rate_limits)
            if not rate['passed']:raise ValueError('Reference timing spike in '+phase['name']+': '+str(rate['violations']))
    ledger=json.loads((p/'study.json').read_text()); key='local_attempts' if args.checkpoint else 'full_attempts'
    budget='physical_local_trial_budget' if args.checkpoint else 'from_reset_trial_budget'
    if len(ledger[key])>=ledger[budget]:raise ValueError('Declared attempt budget exhausted')
    out.mkdir(exist_ok=False); archive=out/'source'; archive.mkdir()
    sources=[Path(__file__),*[Path('src/hri_benchmark')/n for n in
        ['floating_base.py','floating_hand.py','floating_reference.py','bimanual_plate.py',
         'swept_workspace.py','workspace_occupancy.py','h103_shared_workspace.py']]]
    for source in sources:shutil.copy(source,archive/source.name)
    shutil.copytree('src/hri_benchmark', archive/'src/hri_benchmark',
                    ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    (archive/'manifest.json').write_text(json.dumps({
        str(f.relative_to(archive)):sha(f) for f in archive.rglob('*') if f.is_file()
    },indent=2))
    ledger[key].append(dict(name=args.name,status='running',scope='complete one-plate cycle' if not args.checkpoint else 'checkpoint suffix'))
    (p/'study.json').write_text(json.dumps(ledger,indent=2))
    d=mujoco.MjData(m);initial=np.load(p/'initial_standing.npz')
    for k in ('qpos','qvel','mocap_pos','mocap_quat'):getattr(d,k)[:]=initial[k]
    humans=SharedDiningHumans(json.loads((p/'baseline_scene.json').read_text())) if args.moving_humans else None
    if humans:humans.apply(m,d,0.)
    mujoco.mj_forward(m,d);controller=DoubleSupportController(m,d,compensate_joint_friction=True)
    foot0=d.xpos[controller.feet].copy();equations=ConvexHull(d.geom_xpos[controller.contact_geoms,:2]).equations
    spec=mujoco.mjtState.mjSTATE_INTEGRATION
    if args.checkpoint:
        mujoco.mj_setState(m,d,np.load(args.checkpoint)['integration'],spec);mujoco.mj_forward(m,d)
    reset=np.empty(mujoco.mj_stateSize(m,spec));mujoco.mj_getState(m,d,reset,spec);np.savez(out/'reset.npz',integration=reset)
    cal=mujoco.MjModel.from_xml_path(args.calibration)
    hands={s:FloatingHandServo(m,cal,s) for s in ('left','right')}
    baseplan=json.loads((p/'baseline_plan.json').read_text());robot=set(robot_bodies(m))
    normal_local={s:np.array(baseplan['hand_grasp_references'][s]['normals'])@np.array(baseplan['hand_grasp_references'][s]['palm_rotation']) for s in hands}
    palms={s:m.body(s+'_hand_C_MC').id for s in hands};plate=m.body('dish_returned_plate').id
    categories=['robot' if b in robot else 'human' if m.body(int(b)).name.startswith('human_') else 'object' if m.body(int(b)).name.startswith(('dish_','utensil_')) else 'fixture' for b in m.geom_bodyid]
    env=SimpleNamespace(model=m,data=d,geom_categories=categories,
        contact_body_names=[m.body(int(b)).name for b in m.geom_bodyid],contact_geom_names=[m.geom(g).name for g in range(m.ngeom)],
        initial_dishes={m.body(b).name:initial['qpos'][m.jnt_qposadr[m.body_jntadr[b]]:m.jnt_qposadr[m.body_jntadr[b]]+3].copy()
                        for b in range(1,m.nbody) if m.body(b).name.startswith('dish_')})
    env.initial_dishes['dish_returned_plate']=np.array(baseplan['initial_object'])
    floor=m.geom('floor').id; footsets=[set(gs) for gs in controller.foot_geoms];scratch=mujoco.MjData(m)
    object_partners={g for g in range(m.ngeom) if m.geom_bodyid[g] in robot}
    object_partners.add(m.geom('fixture_cart_top').id)
    initial_support={g for g in range(m.ngeom) if (m.geom(g).name or '')=='fixture_dining_top' or
                     (m.geom(g).name or '').startswith(('fixture_table','fixture_ref_return_linen'))}
    workspace=HumanWorkspace(m);gate=ClearanceGate();entry=None
    if not args.checkpoint:
        sw=json.loads((reference/'entry_sweep.json').read_text());entry=SweptHumanClearance(m,sw['cells'],sw['margin'],sw['path_sha256'])
    events=[];failure=None;done=False;index=-1 if entry else 0;phase_start=float(d.time);ready_time=0.;ready_since=None;phase_data=None
    wait_reference=d.qpos.copy(); recorder=Recorder(out,m);start_time=float(d.time);observations=open(out/'observations.jsonl','w')
    cart=np.array(admission['goal_cart']);last_command=None;held_reference=None;cart_descent=0.;support_raise=0.
    clearance=ConvexClearance(m);right_geoms=[g for g in range(m.ngeom)if m.geom_contype[g]and m.body(int(m.geom_bodyid[g])).name.startswith('right_')]
    right_joints=np.array([m.joint('right_'+n+'_joint').id for n in ('shoulder_pitch','shoulder_roll','shoulder_yaw','elbow','wrist_roll','wrist_pitch','wrist_yaw')]);right_qa=m.jnt_qposadr[right_joints]
    idle_contract=admission.get('idle_pose_contract');idle_start={};idle_result=None

    def measured_idle_pose():
        result=lowered_points({s:d.xpos[b].copy()for s,b in palms.items()},idle_start,
            maximum_heights=idle_contract['maximum_palm_height_m'],
            minimum_drop=idle_contract['minimum_drop_from_clearance_m'])
        bends={}
        for s in palms:
            S,E,W=[d.xpos[m.body(s+'_'+n+'_link').id]for n in ('shoulder_yaw','elbow','wrist_pitch')]
            bends[s]=float(np.degrees(elbow_geometry(S,E,W)['bend_rad']))
        result['elbow_bend_deg']=bends
        result['passed']=bool(result['passed'] and min(bends.values())>=idle_contract['minimum_elbow_bend_deg'])
        return result

    def checkpoint(name):
        state=np.empty(mujoco.mj_stateSize(m,spec));mujoco.mj_getState(m,d,state,spec)
        np.savez(out/(name+'_checkpoint.npz'),integration=state,qpos=d.qpos,qvel=d.qvel,time=d.time,
                 foot_positions=controller.foot_positions,foot_rotations=controller.foot_rotations)

    def load_phase(i):
        if phases[i]['name']=='both_withdraw' and idle_contract:
            idle_start.update({s:d.xpos[b].copy()for s,b in palms.items()})
        z=np.load(reference/(phases[i]['name']+'.npz'));t=z['time'];q=z['qpos'].copy()
        rate=reference_rate_check(m,t,q,rate_limits)
        if not rate['passed']:raise ValueError('Reference timing spike '+str(rate['violations']))
        current=d.qpos.copy();velocity=d.qvel.copy()
        for side,h in hands.items():
            # Loaded fingers keep their calibrated servo target. Unloaded fingers
            # rejoin from measured pose/velocity while clearing nearby fixtures.
            if z['closed'][0,0 if side=='left'else 1]>.01:
                current[h.hand.qa]=q[0,h.hand.qa];velocity[h.dofs]=0.
        q=reanchor_suffix(m,t,q,current,velocity,blend_s=min(.15 if phases[i]['name'] in ('left_clear_cart','right_clear_cart','both_withdraw')else .5,float(t[-1])))
        rate=reference_rate_check(m,t,q,rate_limits)
        if not rate['passed']:raise ValueError('Rejoin rate spike '+str(rate['violations']))
        # Check the repaired join against actual humans, fixtures, and self.
        for row in q[t<=min(.5,float(t[-1]))][::2]:
            scratch.qpos[:]=d.qpos
            for j in range(m.njnt):
                if m.jnt_bodyid[j] not in robot:continue
                a=int(m.jnt_qposadr[j]);n=7 if m.jnt_type[j]==int(mujoco.mjtJoint.mjJNT_FREE) else 1
                scratch.qpos[a:a+n]=row[a:a+n]
            scratch.mocap_pos[:]=d.mocap_pos;scratch.mocap_quat[:]=d.mocap_quat;mujoco.mj_forward(m,scratch)
            for c in scratch.contact:
                gs=[int(c.geom1),int(c.geom2)];bs=m.geom_bodyid[gs];ns=[m.body(int(b)).name for b in bs]
                if floor in gs or plate in bs or not any(b in robot for b in bs):continue
                same=any(all(n.startswith(tuple(s+'_'+f for f in ('hand','thumb','index','middle','ring','pinky'))) for n in ns) for s in hands)
                if not same and c.dist<-.0005:raise ValueError('Rejoin collision '+str(ns))
        v,a=reference_derivatives(m,t,q,velocity);return dict(time=t,qpos=q,velocity=v,acceleration=a,closed=z['closed'],preload_n=z['preload_n'] if 'preload_n'in z else None)

    try:
        for tick in range(round(args.max_duration/.01)):
            if humans:humans.apply(m,d,float(d.time))
            mujoco.mj_forward(m,d);measurement=measure(env);access=None
            if index<0:
                name='wait_clear';P=np.array(measurement['position'])
                access=combine_access(workspace.observe(d,P+[-.12,-.12,.03],P+[.12,.12,.30]),entry.observe(d))
                if gate.update(access,d.time)['allowed']:
                    events.append(dict(phase='wait_clear',completed_at=float(d.time),observed_clear_s=gate.duration));index=0;phase_start=float(d.time);phase_data=None
            if index>=0:
                name=phases[index]['name']
                if phase_data is None:phase_data=load_phase(index)
                z=phase_data;t=z['time'];elapsed=float(d.time-phase_start);u=min(elapsed,float(t[-1]))
                target=np.array([np.interp(u,t,z['qpos'][:,j]) for j in range(m.nq)]);mujoco.mj_normalizeQuat(m,target)
                velocity=np.array([np.interp(u,t,z['velocity'][:,j])for j in range(m.nv)]) if elapsed<t[-1] else np.zeros(m.nv)
                acceleration=np.array([np.interp(u,t,z['acceleration'][:,j])for j in range(m.nv)]) if elapsed<t[-1] else np.zeros(m.nv)
                blend=np.array([np.interp(u,t,z['closed'][:,j])for j in range(2)])
                preloads=np.array([np.interp(u,t,z['preload_n'][:,j])for j in range(6)]).reshape(2,3) if z['preload_n']is not None else blend[:,None]*np.array([6.,4.,4.])
            else:target=wait_reference.copy();velocity=np.zeros(m.nv);acceleration=np.zeros(m.nv);blend=np.zeros(2);elapsed=0.;preloads=np.zeros((2,3))
            if name=='right_close' and admission.get('receiver_support_adjustment',False):
                if elapsed>=phase_data['time'][-1] and measurement['hands']['right']['upward_force_n']<.4*.1*9.81:
                    support_raise=min(.007,support_raise+.00003)
                if support_raise:
                    scratch.qpos[:]=target;mujoco.mj_kinematics(m,scratch);b=palms['right']
                    P=scratch.xpos[b].copy()+[0,0,support_raise];B=scratch.xmat[b].reshape(3,3).copy();seed=target[right_qa].copy()
                    def support_forward(x):
                        scratch.qpos[:]=target;scratch.qpos[right_qa]=x;mujoco.mj_kinematics(m,scratch)
                        return scratch.xpos[b].copy(),scratch.xmat[b].reshape(3,3).copy()
                    fitted,evidence=fit_pose_frame(P,B,seed,seed,m.jnt_range[right_joints,0]+.001,m.jnt_range[right_joints,1]-.001,support_forward,active_indices=range(7),max_evaluations=30)
                    if not evidence['kinematic_passed']:raise ValueError('Bounded receiver support adjustment rejected')
                    target[right_qa]=fitted
            if name in ('right_lower_cart','dual_lower_cart'):
                if elapsed>=phase_data['time'][-1] and 'fixture_cart_top'not in measurement['support_geoms']:
                    gap=min(clearance.distance(d,g,m.geom('fixture_cart_top').id,.02)for g in right_geoms)
                    if gap>.002:cart_descent=min(.006,cart_descent+.00003)
                if cart_descent:
                    scratch.qpos[:]=target;mujoco.mj_kinematics(m,scratch);b=palms['right'];P=scratch.xpos[b].copy()-[0,0,cart_descent];B=scratch.xmat[b].reshape(3,3).copy();seed=target[right_qa].copy()
                    def forward(x):
                        scratch.qpos[:]=target;scratch.qpos[right_qa]=x;mujoco.mj_kinematics(m,scratch);return scratch.xpos[b].copy(),scratch.xmat[b].reshape(3,3).copy()
                    fitted,evidence=fit_pose_frame(P,B,seed,seed,m.jnt_range[right_joints,0]+.001,m.jnt_range[right_joints,1]-.001,forward,active_indices=range(7),max_evaluations=30)
                    if not evidence['kinematic_passed']:raise ValueError('Bounded cart descent IK rejected')
                    target[right_qa]=fitted
                    if name=='dual_lower_cart':
                        lj=np.array([m.joint('left_'+n+'_joint').id for n in ('shoulder_pitch','shoulder_roll','shoulder_yaw','elbow','wrist_roll','wrist_pitch','wrist_yaw')]);lqa=m.jnt_qposadr[lj];scratch.qpos[:]=target;mujoco.mj_kinematics(m,scratch);lb=palms['left'];lp=scratch.xpos[lb].copy()-[0,0,cart_descent];lr=scratch.xmat[lb].reshape(3,3).copy();ls=target[lqa].copy()
                        def left_forward(x):
                            scratch.qpos[:]=target;scratch.qpos[lqa]=x;mujoco.mj_kinematics(m,scratch);return scratch.xpos[lb].copy(),scratch.xmat[lb].reshape(3,3).copy()
                        fitted,ev=fit_pose_frame(lp,lr,ls,ls,m.jnt_range[lj,0]+.001,m.jnt_range[lj,1]-.001,left_forward,active_indices=range(7),max_evaluations=30)
                        if not ev['kinematic_passed']:raise ValueError('Donor bounded cart descent rejected')
                        target[lqa]=fitted
                held_reference=target.copy()
            if name in ('right_release','dual_release')and held_reference is not None:
                finger_targets={side:target[h.hand.qa].copy()for side,h in hands.items()};target=held_reference.copy();velocity[:]=0.;acceleration[:]=0.
                for side,h in hands.items():target[h.hand.qa]=finger_targets[side]
            friction=joint_friction_forces(m,d)
            def hand_effort(side):
                h=hands[side];normal=normal_local[side]@d.xmat[palms[side]].reshape(3,3).T
                return h.efforts(d,target[h.hand.qa],normal_directions=normal,
                    loads=preloads[0 if side=='left' else 1],friction=friction)
            motor={}
            for side,h in hands.items():motor.update(zip(h.aids.tolist(),hand_effort(side).tolist()))
            ctrl,diagnostics=controller.command(d,target,velocity,acceleration,actuator_efforts=motor,
                measured_load=measured_object_load(m,d,plate,robot))
            for sub in range(10):
                if humans:humans.apply(m,d,float(d.time))
                mujoco.mj_forward(m,d);friction=joint_friction_forces(m,d)
                for side,h in hands.items():ctrl[h.aids]=hand_effort(side)
                recorder.before_step(d,ctrl,name);contact_time=float(d.time);d.ctrl[:]=ctrl;mujoco.mj_step(m,d)
                measurement=measure(env);loads=np.zeros(2);extra=[];human_force=0.
                for ci,c in enumerate(d.contact):
                    gs=[int(c.geom1),int(c.geom2)];bs=m.geom_bodyid[gs]
                    if not any(b in robot for b in bs):continue
                    w=np.zeros(6);mujoco.mj_contactForce(m,d,ci,w)
                    if floor in gs:
                        for k,fs in enumerate(footsets):
                            if any(g in fs for g in gs):loads[k]+=max(0.,w[0])
                        continue
                    ns=[m.body(int(b)).name for b in bs]
                    if any(n.startswith('human_')for n in ns):human_force+=max(0.,float(w[0]))
                    same=any(all(n.startswith(tuple(s+'_'+f for f in ('hand','thumb','index','middle','ring','pinky')))for n in ns)for s in hands)
                    if all(b in robot for b in bs) and not same and (w[0]>.01 or c.dist<-.0005):
                        extra.append(dict(bodies=ns,force_n=float(w[0]),penetration_m=max(0.,-float(c.dist))))
                margin=float(min(-(equations[:,:2]@d.subtree_com[controller.root,:2]+equations[:,2])))
                slip=float(max(np.linalg.norm(d.xpos[controller.feet,:2]-foot0[:,:2],axis=1)))
                pelvis_tilt=float(np.degrees(np.arccos(np.clip(d.xmat[controller.root].reshape(3,3)[2,2],-1,1))))
                peak=max([x['normal_force_n']for x in measurement['contacts']if x['other_body'].startswith(('left_','right_'))]+[0.])
                allowed=object_partners | (initial_support if name in
                    ('wait_clear','left_ready','left_lower','left_insert','left_close','left_lift') and measurement['lift_m']<.03 else set())
                object_contacts=object_contact_violations(m,d,{plate:allowed},
                    force_limit_n=.01,penetration_limit_m=.0005)
                record=dict(time=float(d.time),contact_state_time=contact_time,phase=name,plate=measurement,
                    foot_load_n=loads.tolist(),com_margin_m=margin,foot_slip_m=slip,pelvis_tilt_deg=pelvis_tilt,
                    peak_hand_contact_n=peak,robot_human_force_n=human_force,robot_self_contacts=extra,
                    forbidden_object_contacts=object_contacts)
                recorder.after_step(record)
                if (measurement['forbidden_contacts'] or extra or object_contacts or peak>25 or (d.time>.3 and min(loads)<20) or
                    margin<.005 or slip>.015 or pelvis_tilt>10 or measurement['tilt_deg']>12 or
                    measurement['protected_displacement_m']>.005 or not np.isfinite(d.qpos).all()):
                    failure=dict(reason='physical_guard',row=record);break
            if failure:break
            mujoco.mj_forward(m,d);scratch.qpos[:]=target;mujoco.mj_kinematics(m,scratch)
            errors={s:dict(position=float(np.linalg.norm(d.xpos[b]-scratch.xpos[b])),angle=float(Rotation.from_matrix(scratch.xmat[b].reshape(3,3)@d.xmat[b].reshape(3,3).T).magnitude()))for s,b in palms.items()}
            observations.write(json.dumps(dict(time=float(d.time),phase=name,objects={m.body(b).name:dict(position=d.xpos[b].tolist(),quaternion_wxyz=d.xquat[b].tolist())for b in range(1,m.nbody)if m.body(b).name.startswith('dish_')},hands=measurement['hands'],plate=measurement,access=access,base_pose=d.qpos[:7].tolist(),palm_errors=errors),separators=(',',':'))+'\n')
            if index>=0:
                motion_finished=elapsed>=phase_data['time'][-1]
                if name=='dual_release':motion_finished=elapsed>=.5*phase_data['time'][-1]
                ready=motion_finished and all(e['position']<.006 and e['angle']<.06 for e in errors.values())
                if name=='left_close':ready=ready and bilateral_support(measurement,'left')
                if name in ('left_lift','left_carry','right_ready','right_insert'):
                    ready=ready and bilateral_support(measurement,'left') and measurement['lift_m']>=.08 and not measurement['support_geoms']
                if name in ('right_close','transfer_load'):ready=ready and receiver_support_ready(measurement)
                if name in ('supported_turn','dual_carry'):
                    ready=ready and all(bilateral_support(measurement,s)for s in hands) and not measurement['support_geoms']
                if name in ('left_release','left_clear'):
                    ready=ready and bilateral_support(measurement,'right') and not measurement['support_geoms']
                if name=='left_clear':ready=ready and sum(measurement['hands']['left']['finger_force_n'].values())<.02
                if name in ('right_lower_cart','right_release','dual_lower_cart','dual_release','left_clear_cart','right_clear_cart','both_withdraw'):
                    ready=ready and 'fixture_cart_top'in measurement['support_geoms'] and measurement['linear_speed_m_s']<.03 and measurement['tilt_deg']<5 and np.linalg.norm(np.array(measurement['position'])[:2]-cart[:2])<.02
                if name in ('dual_release','left_clear_cart','right_clear_cart','both_withdraw'):ready=ready and all(sum(measurement['hands'][s]['finger_force_n'].values())<.02 for s in hands)
                if name=='both_withdraw' and idle_contract:
                    idle_result=measured_idle_pose();ready=ready and idle_result['passed']
                if not ready:ready_since=None
                elif ready_since is None:ready_since=float(d.time)
                ready_time=0. if ready_since is None else float(d.time-ready_since)
                if ready_time >= (.30 if name=='both_withdraw' else .15):
                    checkpoint(name);events.append(dict(phase=name,completed_at=float(d.time),palm_errors=errors));print('COMPLETE',events[-1],flush=True)
                    index+=1;phase_data=None;phase_start=float(d.time);ready_time=0.;ready_since=None
                    if index==len(phases):done=True;break
                elif elapsed>phase_data['time'][-1]+3:
                    failure=dict(reason='transition_evidence_timeout',phase=name,errors=errors,plate=measurement,idle_pose=idle_result);break
            if tick%100==0:print('PHYSICS',round(d.time,2),name,'tilt',round(measurement['tilt_deg'],3),'plate',np.round(measurement['position'],4),'loads',[round(measurement['hands'][s]['upward_force_n'],3)for s in hands],flush=True)
        if not done and failure is None:failure=dict(reason='duration_limit')
    except Exception as exc:
        import traceback
        traceback.print_exc();failure=dict(reason=type(exc).__name__,detail=str(exc))
    checkpoint('terminal');recorder.close(d);observations.close()
    report=dict(passed=bool(done and failure is None),failure=failure,events=events,steps=recorder.count,
        cart_descent_m=cart_descent,receiver_support_raise_m=support_raise,duration_s=float(d.time-start_time),terminal_time_s=float(d.time),goal_cart=cart.tolist(),
        scope='complete one-plate cycle' if not args.checkpoint else 'checkpoint suffix',
        strategy='bimanual placement' if any(x['name']=='dual_lower_cart'for x in phases)else'checkpoint diagnostic',
        full_one_plate_execution=bool(done and failure is None and not args.checkpoint and phases[-1]['name']=='both_withdraw' and any(x['name']=='left_lift'for x in phases)),full_h103_multibatch_success=False,
        scene_sha256=sha(p/'scene.xml'),reference_admission_sha256=sha(reference/'admission.json'),
        calibration_sha256=sha(args.calibration),
        idle_pose_contract=idle_contract,idle_pose_initial={s:v.tolist()for s,v in idle_start.items()},idle_pose_result=idle_result,
        moving_humans=bool(humans),object_attachments=False,state_writes_after_reset=False,
        replay='pending',independent_audit='pending',human_visual_review='pending')
    (out/'report.json').write_text(json.dumps(report,indent=2));ledger[key][-1]['status']='passed' if report['passed']else'failed';(p/'study.json').write_text(json.dumps(ledger,indent=2));print('REPORT',json.dumps(report),flush=True)
    return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('study');parser.add_argument('name');parser.add_argument('--reference',required=True)
    parser.add_argument('--calibration',required=True);parser.add_argument('--checkpoint');parser.add_argument('--moving-humans',action='store_true');parser.add_argument('--max-duration',type=float,default=100.)
    args=parser.parse_args();result=run(args);raise SystemExit(0 if result['passed']else 2)
