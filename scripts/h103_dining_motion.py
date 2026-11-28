"""Record and audit the two-guest dining context; this is not H1-03 task success."""
import argparse,gzip,hashlib,json,time
from pathlib import Path
import h5py,mujoco,numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
from hri_benchmark.dining_scene import build_scene
from hri_benchmark.dining_env import DiningEnv
from hri_benchmark.scene import ROOT

def record(out,seconds=14.,render=True,utensil_mode='attached_context',shared_spec=None):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    attached=utensil_mode=='attached_context'
    if shared_spec is None:
        human=build_scene(out/'scene.xml',utensil_mode=utensil_mode);env=DiningEnv(out/'scene.xml',human=human,ready_reset=False,audit=True)
    else:
        from hri_benchmark.h103_shared_workspace import build_shared_scene,SharedDiningEnv
        if utensil_mode!='attached_context':raise ValueError('Shared scene currently uses incidental attachments')
        build_shared_scene(out/'scene.xml',shared_spec);env=SharedDiningEnv(out/'scene.xml',shared_spec,audit=True);human=env.human
        (out/'shared_scene.json').write_text(json.dumps(shared_spec,indent=2)+'\n')
    m,d=env.model,env.data
    access_rows=[];oracle_rows=[]
    from hri_benchmark.workspace_occupancy import ClearanceGate
    gates={n:ClearanceGate() for n in shared_spec['pickup_envelopes']} if shared_spec else {}
    frames=[];snapshots=[];audit_times=[];nsteps=round(seconds/.02);peak_contact=0.;forbidden_contacts=[];forbidden_utensil_contacts=[];tracking_error=0.
    arms=[];wrist=[];grip=[];orientation=[];axis_errors=[];tip_errors=[];holding=[];fixture_depth=0.;self_depth=0.;worst_fixture=None;worst_self=None
    utensil_ids=[m.body(f'utensil_guest{i+1}').id for i in range(2)]
    fixture_ids=[g for g in range(m.ngeom) if m.geom(g).name.startswith('fixture_') and m.geom_contype[g]]
    pairs=[];moving=[]
    for a in human.actors:
        geom=lambda n:mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_GEOM,a.prefix+n+'_collision')
        gs=[geom(n) for n in a.names if n.startswith(('upperarm','lowerarm','wrist','finger','head'))];gs=[g for g in gs if g>=0];moving+=gs
        torso=[geom(n) for n in ('spine03','spine02','spine01','neck01','head','upperleg01.L','upperleg01.R')];torso=[g for g in torso if g>=0]
        for g in gs:
            if 'head' in m.geom(g).name or 'upperarm' in m.geom(g).name:continue
            pairs.extend((g,o) for o in torso if o!=g)
    for i,b in enumerate(utensil_ids):
        prop_geoms=[g for g in range(m.ngeom) if m.geom_bodyid[g]==b and m.geom_contype[g]]
        moving+=prop_geoms
        owner=human.actors[i].prefix
        for g in prop_geoms:
            for o in range(m.ngeom):
                body=m.body(int(m.geom_bodyid[o])).name
                if not body.startswith(('human_','dish_')) or not m.geom_contype[o]:continue
                if body==owner+'wrist.R' or body.startswith(owner+'finger') and body.endswith('.R'):continue
                pairs.append((g,o))
    option=mujoco.MjvOption();option.geomgroup[3:5]=0;option.sitegroup[:]=0
    renderer=mujoco.Renderer(m,width=800,height=480) if render else None
    path=out/'dining_states.h5'
    with h5py.File(path,'w') as f,gzip.open(out/'dining_contacts.jsonl.gz','wt') as log:
        fields={k:f.create_dataset(k,(nsteps+1,*np.shape(getattr(d,k))),dtype='f8',compression='gzip') for k in ('qpos','qvel','ctrl','mocap_pos','mocap_quat')}
        times=f.create_dataset('time',(nsteps+1,),'f8');finger=f.create_dataset('finger_parameters',(nsteps+1,2,13),'f8')
        for tick in range(nsteps+1):
            t=float(d.time);times[tick]=t
            if shared_spec:
                obs=env.observe();oracle_rows.append(obs)
                access_rows.append(dict(time_s=t,plates={n:dict(access=env.pickup_access(n),gate=gates[n].update(env.pickup_access(n),t)) for n in gates}))
            for k,ds in fields.items():ds[tick]=getattr(d,k)
            finger[tick]=[list(a.grip['parameters'])+([.7,.9,.65,0.] if len(a.grip['parameters'])==9 else []) for a in human.actors]
            arms.append([[a.coordinates(t)[s] for s in ('L','R')] for a in human.actors]);wrist.append([[d.xpos[m.body(a.prefix+'wrist.'+s).id].copy() for s in ('L','R')] for a in human.actors])
            errors=[];angles=[];axis_row=[];tip_row=[];retained=[]
            for i,a in enumerate(human.actors):
                b=utensil_ids[i];w=m.body(a.prefix+'wrist.R').id;wr=d.xmat[w].reshape(3,3);ur=d.xmat[b].reshape(3,3)
                expected=d.xpos[w]+wr@(np.array(a.grip['fork_position'])+np.array(a.grip['fork_rotation'])@[.105,0,0]);actual=d.xpos[b]+ur@[.105,0,0]
                errors.append(float(np.linalg.norm(actual-expected)));angles.append(float(Rotation.from_matrix(ur@(wr@a.grip['fork_rotation']).T).magnitude()))
                expected_rotation=wr@np.asarray(a.grip['fork_rotation']);axis_row.append(float(np.arccos(np.clip(ur[:,0]@expected_rotation[:,0],-1.,1.))))
                actual_tip=d.xpos[b]+ur@[-.065,0,0];expected_tip=d.xpos[w]+wr@(np.asarray(a.grip['fork_position'])+np.asarray(a.grip['fork_rotation'])@[-.065,0,0]);tip_row.append(float(np.linalg.norm(actual_tip-expected_tip)))
                fingers=set()
                for ci,c in enumerate(d.contact):
                    gids=[int(c.geom1),int(c.geom2)];bids=m.geom_bodyid[gids]
                    if b not in bids:continue
                    force=np.zeros(6);mujoco.mj_contactForce(m,d,ci,force);other=m.body(int(bids[1-list(bids).index(b)])).name
                    if force[0]>.01 and other.startswith(a.prefix+'finger'):fingers.add(other.split('-')[0])
                retained.append(len(fingers)>=2 and a.prefix+'finger1' in fingers)
                pos,rot=a.pose(t)
                for name in ['wrist.R']+[n for n in a.names if n.startswith('finger') and n.endswith('.R')]:
                    tracking_error=max(tracking_error,float(np.linalg.norm(d.xpos[m.body(a.prefix+name).id]-pos[name])))
            grip.append(errors);orientation.append(angles);axis_errors.append(axis_row);tip_errors.append(tip_row);holding.append(retained)
            for g in moving:
                for o in fixture_ids:
                    if np.linalg.norm(d.geom_xpos[g]-d.geom_xpos[o])>m.geom_rbound[g]+m.geom_rbound[o]+.002:continue
                    depth=max(0.,-float(mujoco.mj_geomDistance(m,d,g,o,.004,None)))
                    if depth>fixture_depth:fixture_depth=depth;worst_fixture=dict(time=t,geoms=[m.geom(g).name,m.geom(o).name])
            for g,o in pairs:
                depth=max(0.,-float(mujoco.mj_geomDistance(m,d,g,o,.004,None)))
                if depth>self_depth:self_depth=depth;worst_self=dict(time=t,geoms=[m.geom(g).name,m.geom(o).name])
            if tick%4==0 and renderer is not None:
                panels=[]
                for name in ('front','diners'):
                    renderer.update_scene(d,camera=name,scene_option=option);panels.append(renderer.render().copy())
                frame=Image.fromarray(np.concatenate(panels,axis=1));frames.append(frame)
                if tick%100==0:frame.save(out/f'dining_{tick//50:02d}s.jpg',quality=90)
            if tick%50==0:print(json.dumps(dict(time=t,grip_center_error_m=errors,holding=retained if not attached else 'attached_context')),flush=True)
            if tick<nsteps:
                env.step({})
                for row in env.audit_rows:
                    log.write(json.dumps(row)+'\n');audit_times.append(row['time'])
                    for c in row.get('incidental_prop_contacts',[]):
                        owner=human.actors[int(c['prop_body'][-1])-1].prefix
                        other=c['other_body']
                        if not (other==owner+'wrist.R' or other.startswith(owner+'finger') and other.endswith('.R')):
                            forbidden_utensil_contacts.append(dict(time=row['time'],**c))
                    for c in row['human_contact_measurements']['contacts']:
                        peak_contact=max(peak_contact,c['normal_force_n'])
                        if c['other_category'] in ('robot','fixture'):forbidden_contacts.append(dict(time=row['time'],**c))
                        if c['other_body'].startswith('utensil_'):
                            owner=human.actors[int(c['other_body'][-1])-1].prefix
                            if not (c['human_body'].startswith(owner+'finger') and c['human_body'].endswith('.R') or c['human_body']==owner+'wrist.R'):
                                forbidden_utensil_contacts.append(dict(time=row['time'],**c))
        f.attrs['scope']='Dining context only. Robot holds its posture; no clearing task execution.'
        f.attrs['utensil_mode']=utensil_mode
        f.attrs['grasp_retention_evaluated']=not attached
    if renderer:renderer.close()
    if frames:
        # 12.5 Hz frames; the final duplicate terminal frame has no extra display dwell.
        frames[0].save(out/'dining_motion.webp',save_all=True,append_images=frames[1:-1],duration=80,loop=0,quality=80,method=4)
    q=np.asarray(arms);wp=np.asarray(wrist);v=np.diff(q,axis=0)/.02;acc=np.diff(v,axis=0)/.02;speed=np.linalg.norm(np.diff(wp,axis=0)/.02,axis=-1)
    low=np.stack([[a.arms[s].low for s in ('L','R')] for a in human.actors]);high=np.stack([[a.arms[s].high for s in ('L','R')] for a in human.actors])
    np.savez_compressed(out/'dining_motion_metrics.npz',time=np.arange(nsteps+1)*.02,arm_coordinates=q,wrist_positions=wp,grip_center_error_m=grip,utensil_orientation_error_rad=orientation,opposing_finger_contacts=holding,utensil_axis_error_rad=axis_errors,utensil_tip_error_m=tip_errors)
    checks=dict(utensil_axis_stability=bool(np.max(axis_errors)<np.deg2rad(10)),utensil_tip_stability=bool(np.max(tip_errors)<.035),joint_limits=bool(np.all(q>=low-1e-8) and np.all(q<=high+1e-8)),arm_speed=bool(abs(v).max()<=1.5),arm_acceleration=bool(abs(acc).max()<=12),wrist_speed=bool(speed.max()<=.65),hand_tracking=tracking_error<.004,utensils_contact_owner_hand_only=not forbidden_utensil_contacts,utensils_retained=bool(np.asarray(holding)[1:].all()),grip_center_drift=bool(np.max(grip)<.02),no_robot_or_fixture_contact=not forbidden_contacts,arm_fixture_clearance=fixture_depth<=.001,arm_body_clearance=self_depth<=.003,complete_1khz_contacts=bool(len(audit_times)==nsteps*20 and np.allclose(np.diff(np.r_[0,audit_times]),.001,atol=1e-9,rtol=0)))
    if attached:
        # Fixed-transform consistency is an attachment check, never grasp evidence.
        checks.pop('utensils_retained')
        checks['attachment_transform_consistency']=bool(np.max(grip)<1e-9 and np.max(orientation)<1e-9)
    report=dict(status='dining_context_diagnostic',full_task_success=False,passed=all(checks.values()),checks=checks,duration_s=float(d.time),actor_count=2,utensil_count=2,utensil_mode=utensil_mode,utensil_attachment=attached,grasp_retention_evaluated=not attached,utensil_role='incidental_human_prop',utensils_task_success_relevant=False,cart_collection_executed=False,utensil_pose_writes_after_reset=False,hand_model=('Kinematic hands with rigidly attached incidental forks and fitted finger poses; holding is animation assistance.' if attached else 'Dynamic hand bones track mocap targets through compliant constraints; forks have only free joints and contacts.'),peak_arm_speed_rad_s=float(abs(v).max()),peak_arm_acceleration_rad_s2=float(abs(acc).max()),peak_wrist_speed_m_s=float(speed.max()),max_hand_tracking_error_m=tracking_error,max_grip_center_error_m=np.max(grip,axis=0).tolist(),max_utensil_axis_error_deg=np.rad2deg(np.max(axis_errors,axis=0)).tolist(),max_utensil_tip_error_m=np.max(tip_errors,axis=0).tolist(),friction_solver=dict(cone='elliptic',impratio=float(m.opt.impratio),noslip_iterations=int(m.opt.noslip_iterations)),max_utensil_orientation_error_deg=np.rad2deg(np.max(orientation,axis=0)).tolist(),opposing_contact_fraction=None if attached else np.asarray(holding)[1:].mean(0).tolist(),max_human_contact_force_n=peak_contact,forbidden_utensil_contact_count=len(forbidden_utensil_contacts),forbidden_contact_count=len(forbidden_contacts),forbidden_contact_examples=forbidden_contacts[:10],max_arm_fixture_penetration_m=fixture_depth,worst_fixture_pair=worst_fixture,max_arm_body_penetration_m=self_depth,worst_body_pair=worst_self,contact_summary=env.contact_meter.summary(),human_review='pending',limitations=['Scripted dining gestures; no food acquisition or ingestion physics.','Attached incidental props are animation assistance, not physical grasp evidence.' if attached else 'Human torso and limbs are kinematic; hand servos are not a biomechanical muscle model.','No complete H1-03 robot clearing workflow.'],artifact_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [out/'scene.xml',path,out/'dining_contacts.jsonl.gz']})
    report['contact_summary']['interpretation']=('MuJoCo loads on kinematic body envelopes; attached-prop contacts are logged separately. Fixed-body overlap requires geometric screening; no tissue pressure or injury calibration.' if attached else 'MuJoCo loads on kinematic body envelopes and servo-tracked dynamic hand surfaces; no tissue pressure or injury calibration')
    if shared_spec:
        with gzip.open(out/'oracle.jsonl.gz','wt') as stream:
            for row in oracle_rows:stream.write(json.dumps(row,separators=(',',':'))+'\n')
        (out/'access.json').write_text(json.dumps(access_rows,indent=2)+'\n')
        report['scene_variant']=shared_spec['id']
        report['left_wrist_travel_m']=np.linalg.norm(np.diff(wp[:,:,0],axis=0),axis=-1).sum(0).tolist()
        report['left_arm_usage']='Both diners perform table-to-napkin movements; robot left arm is parked low. No left-hand robot grasp is claimed.'
        report['pickup_gate_scope']='Current-geometry permission signals only; no plate pickup or full robot swept-path validation in this context recording.'
        report['artifact_sha256'].update({p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [out/'shared_scene.json',out/'access.json',out/'oracle.jsonl.gz']})
    (out/'dining_motion_report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:v for k,v in report.items() if k not in ('contact_summary','forbidden_contact_examples')},indent=2));return report

def replay(out):
    """Fresh control replay: resimulate fixed controls and actor inputs, never playback qpos."""
    from hri_benchmark.dining_scene import DiningHumans
    out=Path(out)
    with h5py.File(out/'dining_states.h5') as f:mode=f.attrs.get('utensil_mode','free_contact')
    if (out/'shared_scene.json').exists():
        from hri_benchmark.h103_shared_workspace import SharedDiningEnv
        env=SharedDiningEnv(out/'scene.xml',json.loads((out/'shared_scene.json').read_text()))
    else:
        human=DiningHumans(utensil_mode=mode);env=DiningEnv(out/'scene.xml',human=human,ready_reset=False)
    maxima={k:0. for k in ('qpos','qvel','ctrl','mocap_pos','mocap_quat')}
    with h5py.File(out/'dining_states.h5') as f:
        for i,t in enumerate(f['time']):
            if i:env.step({})
            if abs(env.data.time-t)>1e-9:raise RuntimeError('Replay time mismatch')
            for k in maxima:maxima[k]=max(maxima[k],float(np.max(abs(getattr(env.data,k)-f[k][i]))))
            if i%100==0:print('Replay time',float(t),'max state error',max(maxima.values()),flush=True)
    result=dict(passed=max(maxima.values())<1e-9,utensil_mode=mode,maximum_error_by_field=maxima,method='Fresh simulator, fixed robot commands and versioned human controls; no state playback',duration_s=float(env.data.time),artifact_sha256={n:hashlib.sha256((out/n).read_bytes()).hexdigest() for n in ('scene.xml','dining_states.h5')})
    (out/'dining_replay_report.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2));return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',default=str(ROOT/'evaluations/h103_scene'));p.add_argument('--seconds',type=float,default=14.);p.add_argument('--no-render',action='store_true');p.add_argument('--replay',action='store_true');p.add_argument('--utensil-mode',choices=('attached_context','free_contact'),default='attached_context');a=p.parse_args()
    result=replay(a.out) if a.replay else record(a.out,a.seconds,not a.no_render,a.utensil_mode)
    raise SystemExit(0 if result['passed'] else 1)
