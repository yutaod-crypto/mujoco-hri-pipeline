"""Bounded free-base standing/reaching probe; no manipulation-success claim."""
import argparse
import hashlib
import json
import shutil
from pathlib import Path

import h5py
import mujoco
import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from hri_benchmark.floating_base import DoubleSupportController, robot_bodies
from hri_benchmark.floating_reference import require_reference, bind_reference


def simulate(study, name, reference, duration):
    study = Path(study); ledger = json.loads((study/'study.json').read_text())
    if Path(name).name != name or name in ('.', '..'):
        raise ValueError('Use a single attempt directory name')
    require_reference(study, reference, duration)
    if len(ledger['physical_attempts']) >= ledger['physical_trial_budget']:
        raise ValueError('Study physical-trial budget exhausted')
    out = study/name; out.mkdir(exist_ok=False)
    archive=out/'source';archive.mkdir()
    root=Path(__file__).resolve().parents[1]
    sources=[Path(__file__),root/'src/hri_benchmark/floating_base.py',root/'src/hri_benchmark/floating_reference.py']
    for path in sources:shutil.copyfile(path,archive/path.name)
    (archive/'manifest.json').write_text(json.dumps({p.name:hashlib.sha256(p.read_bytes()).hexdigest()for p in sources},indent=2))
    ledger['physical_attempts'].append(dict(name=name, status='running'))
    (study/'study.json').write_text(json.dumps(ledger, indent=2))
    m = mujoco.MjModel.from_xml_path(str(study/'scene.xml')); d = mujoco.MjData(m)
    initial = np.load(study/'initial_standing.npz')
    for key in ('qpos', 'qvel', 'mocap_pos', 'mocap_quat'):
        getattr(d, key)[:] = initial[key]
    mujoco.mj_forward(m, d)
    controller = DoubleSupportController(m, d)
    q0 = d.qpos.copy(); feet0 = d.xpos[controller.feet].copy()
    roots = set(robot_bodies(m)); robot_geoms = {g for g in range(m.ngeom) if m.geom_bodyid[g] in roots}
    foot_sets = [set(gs) for gs in controller.foot_geoms]
    floor = m.geom('floor').id
    polygon = ConvexHull(d.geom_xpos[controller.contact_geoms, :2])
    equations = polygon.equations
    references = np.load(reference) if reference else None
    reference_velocities=None;reference_accelerations=None
    if references is not None:
        grid=references['time'];q=references['qpos'];reference_velocities=np.zeros((len(grid),m.nv))
        if len(grid)<3 or np.any(np.diff(grid)<=0):raise ValueError('Increasing reference times required')
        for i in range(1,len(grid)-1):
            mujoco.mj_differentiatePos(m,reference_velocities[i],float(grid[i+1]-grid[i-1]),q[i-1],q[i+1])
        reference_accelerations=np.gradient(reference_velocities,grid,axis=0)
    state_spec = mujoco.mjtState.mjSTATE_INTEGRATION
    reset = np.empty(mujoco.mj_stateSize(m, state_spec)); mujoco.mj_getState(m, d, reset, state_spec)
    np.savez(out/'reset.npz',integration=reset)
    times=[]; states=[]; velocities=[]; controls=[]; audits=[]
    failure=None; step_count=0; dt=.01; substeps=round(dt/m.opt.timestep)
    if abs(substeps*m.opt.timestep-dt)>1e-10:
        raise ValueError('Control period must divide physics period')
    peak_force=0.; min_margin=1.; min_load=np.ones(2)*np.inf; max_slip=0.; max_tilt=0.; max_palm_error=0.
    refdata=mujoco.MjData(m); palm=m.body('left_hand_C_MC').id
    try:
        for step in range(round(duration/dt)):
            if references is None:
                target=q0.copy()
            else:
                target=np.array([np.interp(d.time,references['time'],references['qpos'][:,j]) for j in range(m.nq)])
                mujoco.mj_normalizeQuat(m,target)
            mujoco.mj_forward(m,d)
            velocity=None if references is None else np.array([np.interp(d.time,grid,reference_velocities[:,j])for j in range(m.nv)])
            acceleration=None if references is None else np.array([np.interp(d.time,grid,reference_accelerations[:,j])for j in range(m.nv)])
            command,diagnostic=controller.command(d,target,velocity,acceleration)
            times.append(d.time);states.append(d.qpos.copy());velocities.append(d.qvel.copy());controls.append(command.copy())
            d.ctrl[:]=command
            for _ in range(substeps):
                mujoco.mj_step(m,d);step_count+=1
                loads=np.zeros(2);bad=[]
                for i,c in enumerate(d.contact):
                    g1,g2=int(c.geom1),int(c.geom2)
                    if g1 not in robot_geoms and g2 not in robot_geoms:continue
                    wrench=np.zeros(6);mujoco.mj_contactForce(m,d,i,wrench)
                    normal=max(0.,float(wrench[0]))
                    for side,gs in enumerate(foot_sets):
                        if (g1==floor and g2 in gs) or (g2==floor and g1 in gs):loads[side]+=normal
                    if floor in (g1,g2) and any(g1 in gs or g2 in gs for gs in foot_sets):continue
                    names=[m.body(int(m.geom_bodyid[g])).name for g in (g1,g2)]
                    # Incidental same-hand finger contact is not a body collision.
                    same_hand=any(all(n.startswith(tuple(side+'_'+f for f in ('thumb','index','middle','ring','pinky','hand'))) for n in names) for side in ('left','right'))
                    if not same_hand and normal>1.:
                        bad.append(dict(geoms=[m.geom(g).name for g in (g1,g2)],bodies=names,force_n=normal));peak_force=max(peak_force,normal)
                com=d.subtree_com[controller.root,:2]
                margin=float(np.min(-(equations[:,:2]@com+equations[:,2])))
                slip=float(np.max(np.linalg.norm(d.xpos[controller.feet,:2]-feet0[:,:2],axis=1)))
                tilt=float(np.degrees(np.arccos(np.clip(d.xmat[controller.root].reshape(3,3)[2,2],-1,1))))
                if d.time>.3:
                    min_load=np.minimum(min_load,loads);min_margin=min(min_margin,margin)
                max_slip=max(max_slip,slip);max_tilt=max(max_tilt,tilt)
                if bad:failure='unexpected_robot_contact'
                if d.time>.3 and min(loads)<20:failure='lost_double_support'
                if margin<.005:failure='COM_left_declared_support_margin'
                if slip>.015 or tilt>10:failure='foot_slip_or_pelvis_tilt'
                if not np.isfinite(d.qpos).all():failure='nonfinite_state'
                if failure:break
            refdata.qpos[:]=target;mujoco.mj_kinematics(m,refdata)
            error=float(np.linalg.norm(d.xpos[palm]-refdata.xpos[palm]));max_palm_error=max(max_palm_error,error)
            audits.append(dict(time=float(d.time),foot_load_n=loads.tolist(),com_margin_m=margin,
                               foot_slip_m=slip,pelvis_tilt_deg=tilt,palm_tracking_error_m=error,
                               unexpected_contacts=bad,qp_residual=diagnostic['dynamics_residual']))
            if step%100==0:print('PHYSICS',name,round(d.time,3),'foot load',np.round(loads,1),'slip',round(slip,5),'palm',round(error,5),flush=True)
            if failure:break
    except Exception as exc:
        failure=type(exc).__name__+': '+str(exc)
    if max_palm_error>.025 and failure is None:failure='palm_tracking_error'
    with h5py.File(out/'trajectory.h5','w') as f:
        for key,values in [('time',times),('qpos',states),('qvel',velocities),('ctrl',controls)]:f[key]=values
        f['terminal_qpos']=d.qpos;f['terminal_qvel']=d.qvel
        f['mocap_pos']=d.mocap_pos;f['mocap_quat']=d.mocap_quat
    report=dict(free_base_maneuver_passed=failure is None,manipulation_success=False,walking_verified=False,
                failure=failure,duration_s=float(d.time),commands=len(controls),physics_steps=step_count,
                maximum_foot_slip_m=max_slip,minimum_foot_load_n=min_load.tolist(),minimum_com_margin_m=min_margin,
                maximum_pelvis_tilt_deg=max_tilt,maximum_palm_tracking_error_m=max_palm_error,
                peak_unexpected_contact_force_n=peak_force,base_displacement_m=(d.qpos[:3]-q0[:3]).tolist(),
                gravity_compensation=False,external_support=False,root_actuator=False,state_writes_after_reset=False,
                actor_mode='fixed observed dining snapshot for isolated balance study',human_review='pending',
                scene_sha256=hashlib.sha256((study/'scene.xml').read_bytes()).hexdigest())
    report['reference_bindings']=bind_reference(study,reference)if reference else None
    report['minimum_foot_load_n']=[float(v)if np.isfinite(v)else None for v in min_load]
    (out/'report.json').write_text(json.dumps(report,indent=2));(out/'audit.json').write_text(json.dumps(audits,indent=2))
    ledger['physical_attempts'][-1].update(status='passed' if failure is None else 'failed',report=str(out/'report.json'))
    (study/'study.json').write_text(json.dumps(ledger,indent=2))
    print('RESULT',json.dumps(report),flush=True)
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('study',type=Path);p.add_argument('name');p.add_argument('--reference',type=Path);p.add_argument('--duration',type=float,default=3.)
    a=p.parse_args();r=simulate(a.study,a.name,a.reference,a.duration);raise SystemExit(0 if r['free_base_maneuver_passed'] else 2)
