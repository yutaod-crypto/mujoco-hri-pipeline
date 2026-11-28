"""Independent issued-motor replay and physical audit for floating plate records."""
import argparse
import json
from pathlib import Path
import hashlib
import tempfile

import h5py
import mujoco
import numpy as np
from scipy.spatial import ConvexHull

from hri_benchmark.floating_base import robot_bodies


def replay(study, name, output=None, relocate_assets=False):
    p=Path(study);out=p/name;report=json.loads((out/'report.json').read_text())
    scene_sha=hashlib.sha256((p/'scene.xml').read_bytes()).hexdigest()
    if report.get('scene_sha256',scene_sha)!=scene_sha:raise ValueError('Scene changed since execution')
    asset_changes=[]
    if relocate_assets:
        from replay_example import relocate
        with tempfile.TemporaryDirectory(prefix='hri-floating-replay-') as folder:
            relocated=Path(folder)/'scene.xml'
            asset_changes=relocate(p/'scene.xml',relocated)
            m=mujoco.MjModel.from_xml_path(str(relocated))
    else:
        m=mujoco.MjModel.from_xml_path(str(p/'scene.xml'))
    d=mujoco.MjData(m)
    initial=np.load(p/'initial_standing.npz');d.qpos[:]=initial['qpos'];mujoco.mj_forward(m,d)
    robot=set(robot_bodies(m));plate=m.body('dish_returned_plate').id;floor=m.geom('floor').id;cart=m.geom('fixture_cart_top').id
    feet=[m.body(s+'_ankle_roll_link').id for s in ('left','right')];foot0=d.xpos[feet].copy()
    footsets=[{g for g in range(m.ngeom)if m.geom_bodyid[g]==b and m.geom_contype[g]} for b in feet]
    footgeoms=sorted(set.union(*footsets));equations=ConvexHull(d.geom_xpos[footgeoms,:2]).equations
    root=m.body('pelvis').id;plate_initial=d.xpos[plate].copy();protected={b:d.xpos[b].copy()for b in range(1,m.nbody)if m.body(b).name.startswith('dish_') and b!=plate}
    mujoco.mj_setState(m,d,np.load(out/'reset.npz')['integration'],mujoco.mjtState.mjSTATE_INTEGRATION)
    failures=[];peak=0.;tilt_peak=0.;slip_peak=0.;minimum_load=np.full(2,np.inf);minimum_margin=1.;qerror=0.;verror=0.;terror=0.;effort_excess=0.;settled=0.;max_lift=0.;human_impulses={};human_peaks={};bilateral_steps={s:0 for s in ('left','right')};n=0
    idle_contract=report.get('idle_pose_contract');idle_start=None;idle_pose=None
    with h5py.File(out/'trajectory.h5')as f:
        mocap_static=f['mocap_pos'].ndim==2
        if mocap_static:d.mocap_pos[:]=f['mocap_pos'];d.mocap_quat[:]=f['mocap_quat']
        for begin in range(0,len(f['time']),1000):
            end=min(len(f['time']),begin+1000);block={k:f[k][begin:end]for k in ('time','qpos','qvel','ctrl')}
            phase_names=f['phase'][begin:end].astype(str)
            effort_excess=max(effort_excess,float(np.max(block['ctrl']-m.actuator_forcerange[:,1])),float(np.max(m.actuator_forcerange[:,0]-block['ctrl'])))
            if not mocap_static:block.update({k:f[k][begin:end]for k in ('mocap_pos','mocap_quat')})
            for i in range(end-begin):
                n+=1;qerror=max(qerror,float(np.max(abs(d.qpos-block['qpos'][i]))));verror=max(verror,float(np.max(abs(d.qvel-block['qvel'][i]))));terror=max(terror,abs(float(d.time-block['time'][i])))
                if not mocap_static:d.mocap_pos[:]=block['mocap_pos'][i];d.mocap_quat[:]=block['mocap_quat'][i]
                mujoco.mj_forward(m,d)
                if idle_contract and idle_start is None and phase_names[i]=='both_withdraw':
                    idle_start={s:d.xpos[m.body(s+'_hand_C_MC').id].copy()for s in ('left','right')}
                d.ctrl[:]=block['ctrl'][i];mujoco.mj_step(m,d)
                loads=np.zeros(2);finger={s:np.zeros(5)for s in ('left','right')};cart_force=0.;bad=[]
                for ci,c in enumerate(d.contact):
                    gs=[int(c.geom1),int(c.geom2)];bs=m.geom_bodyid[gs]
                    if not (any(b in robot for b in bs) or plate in bs):continue
                    ns=[m.body(int(b)).name for b in bs];w=np.zeros(6);mujoco.mj_contactForce(m,d,ci,w);normal=max(0.,float(w[0]))
                    if floor in gs:
                        foot_contact=False
                        for k,fs in enumerate(footsets):
                            if any(g in fs for g in gs):loads[k]+=normal;foot_contact=True
                        if foot_contact:continue
                    if plate in bs:
                        other=1 if bs[0]==plate else 0
                        if cart in gs:cart_force+=normal
                        for side in finger:
                            for j,fing in enumerate(('thumb','index','middle','ring','pinky')):
                                if ns[other].startswith(side+'_'+fing+'_'):finger[side][j]+=normal;peak=max(peak,normal)
                        if ns[other].startswith(('human_','dish_','utensil_')) or (bs[other]not in robot and cart not in gs):
                            # Initial table support is permitted before pickup.
                            geom_name=m.geom(gs[other]).name or ''
                            initial_support=(max_lift<.03 and
                                (geom_name=='fixture_dining_top' or geom_name.startswith(('fixture_table','fixture_ref_return_linen'))))
                            if not initial_support and (normal>.01 or c.dist<-.0005):bad.append(dict(bodies=ns,geoms=[m.geom(g).name for g in gs],normal_force_n=normal))
                    if any(b in robot for b in bs):
                        same=any(all(nm.startswith(tuple(side+'_'+fing for fing in ('hand','thumb','index','middle','ring','pinky')))for nm in ns)for side in finger)
                        if not same and plate not in bs and (normal>.01 or c.dist<-.0005):bad.append(dict(bodies=ns,normal_force_n=normal))
                    for body,nm in zip(bs,ns):
                        if nm.startswith('human_'):
                            human_impulses[nm]=human_impulses.get(nm,0.)+normal*m.opt.timestep;human_peaks[nm]=max(human_peaks.get(nm,0.),normal)
                margin=float(min(-(equations[:,:2]@d.subtree_com[root,:2]+equations[:,2])))
                slip=float(max(np.linalg.norm(d.xpos[feet,:2]-foot0[:,:2],axis=1)));slip_peak=max(slip_peak,slip)
                tilt=float(np.degrees(np.arccos(np.clip(d.xmat[plate].reshape(3,3)[2,2],-1,1))));tilt_peak=max(tilt_peak,tilt)
                base_tilt=float(np.degrees(np.arccos(np.clip(d.xmat[root].reshape(3,3)[2,2],-1,1))))
                if d.time>.3:minimum_load=np.minimum(minimum_load,loads);minimum_margin=min(minimum_margin,margin)
                displacement=max([float(np.linalg.norm(d.xpos[b]-P))for b,P in protected.items()]+[0.])
                max_lift=max(max_lift,float(d.xpos[plate,2]-plate_initial[2]))
                for side,forces in finger.items():
                    if forces[0]>=.1 and forces[1:].sum()>=.2:bilateral_steps[side]+=1
                velocity=np.zeros(6);mujoco.mj_objectVelocity(m,d,mujoco.mjtObj.mjOBJ_BODY,plate,velocity,0)
                final_ok=(cart_force>.01 and tilt<5 and np.linalg.norm(velocity[3:])<.03 and
                    np.linalg.norm(d.xpos[plate,:2]-np.array(report['goal_cart'])[:2])<.02 and all(v.sum()<.02 for v in finger.values()))
                settled=settled+m.opt.timestep if final_ok else 0.
                if bad or peak>25 or (d.time>.3 and min(loads)<20) or margin<.005 or slip>.015 or base_tilt>10 or tilt>12 or displacement>.005:
                    if len(failures)<10:failures.append(dict(time=float(d.time),unexpected_contacts=bad,plate_tilt_deg=tilt,foot_load_n=loads.tolist(),com_margin_m=margin,foot_slip_m=slip,pelvis_tilt_deg=base_tilt,protected_displacement_m=displacement))
            print('REPLAY',end,'/',len(f['time']),'max_error',qerror,verror,flush=True)
        qerror=max(qerror,float(np.max(abs(d.qpos-f['terminal_qpos'][:]))));verror=max(verror,float(np.max(abs(d.qvel-f['terminal_qvel'][:]))))
    if idle_contract:
        # Independent geometric endpoint calculation, not the runtime's result
        # or its helper. Joint encoder values alone cannot establish lowering.
        mujoco.mj_forward(m,d);points={};idle_ok=idle_start is not None
        for s in ('left','right'):
            palm=d.xpos[m.body(s+'_hand_C_MC').id]
            S,E,W=[d.xpos[m.body(s+'_'+n+'_link').id]for n in ('shoulder_yaw','elbow','wrist_pitch')]
            upper,lower=E-S,W-E
            bend=float(np.degrees(np.arccos(np.clip(upper@lower/(np.linalg.norm(upper)*np.linalg.norm(lower)),-1,1))))
            drop=float(idle_start[s][2]-palm[2])if idle_start is not None else 0.
            points[s]=dict(height_m=float(palm[2]),drop_m=drop,elbow_bend_deg=bend)
            idle_ok=idle_ok and palm[2]<=idle_contract['maximum_palm_height_m'][s] and drop>=idle_contract['minimum_drop_from_clearance_m'] and bend>=idle_contract['minimum_elbow_bend_deg']
        idle_pose=dict(passed=bool(idle_ok),points=points)
        if not idle_ok:failures.append(dict(reason='idle_pose_contract',measurement=idle_pose))
    attached=any(int(m.eq_type[i])==int(mujoco.mjtEq.mjEQ_WELD)and plate in (m.eq_obj1id[i],m.eq_obj2id[i])for i in range(m.neq))
    unassisted=(m.joint('robot_floating_base').id not in m.actuator_trnid[:,0] and
                not np.any(m.body_gravcomp[list(robot)]) and not np.any(d.qfrc_applied) and not np.any(d.xfrc_applied))
    result=dict(replay_passed=qerror<1e-8 and verror<1e-7 and terror<1e-8,maximum_qpos_error=qerror,maximum_qvel_error=verror,maximum_clock_error_s=terror,
        physical_audit_passed=not failures and not attached and unassisted and effort_excess<1e-7,
        unassisted_floating_base=bool(unassisted),maximum_motor_effort_excess_nm=effort_excess,final_cart_release_stable_s=settled,
        maximum_plate_tilt_deg=tilt_peak,maximum_plate_lift_m=max_lift,minimum_foot_load_n=minimum_load.tolist(),
        minimum_com_margin_m=minimum_margin,maximum_foot_slip_m=slip_peak,peak_hand_contact_n=peak,
        human_contact_impulse_n_s=human_impulses,human_contact_peak_n=human_peaks,
        bilateral_contact_duration_s={s:k*m.opt.timestep for s,k in bilateral_steps.items()},failures=failures,
        steps=n,scene_sha256=scene_sha,trajectory_sha256=hashlib.sha256((out/'trajectory.h5').read_bytes()).hexdigest(),
        complete_one_plate_verified=False,full_h103_multibatch_success=False,
        relocated_assets=asset_changes)
    result['idle_pose']=idle_pose
    result['complete_one_plate_verified']=bool(report.get('full_one_plate_execution') and result['replay_passed'] and result['physical_audit_passed'] and settled>=.299 and max_lift>=.08 and report.get('moving_humans'))
    destination=Path(output) if output else out/'independent_audit.json'
    destination.write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2));return result

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('study');p.add_argument('name')
    p.add_argument('--output');p.add_argument('--relocate-assets',action='store_true')
    a=p.parse_args();result=replay(a.study,a.name,a.output,a.relocate_assets)
    raise SystemExit(0 if result['replay_passed'] and result['physical_audit_passed'] else 2)
