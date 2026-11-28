"""Audit recorded human bone transforms, independently of controller phase flags."""
import argparse, gzip, hashlib, json
from pathlib import Path
import h5py, mujoco, numpy as np
from scipy.spatial.transform import Rotation as R
from hri_benchmark.human import HumanRig
from hri_benchmark.human_arm import AnatomicalArm, COORDINATES, LOW_DEG, HIGH_DEG, turn


def decode(arm, rotations):
    s=arm.side
    upper=rotations['shoulder01.'+s].T@rotations['upperarm01.'+s]
    shoulder=R.from_matrix(upper@arm.base.T).as_euler('YXZ')
    shoulder*=np.array([1,-arm.sign,-1])
    lower=rotations['upperarm02.'+s].T@rotations['lowerarm01.'+s]
    rv=R.from_matrix(lower).as_rotvec();hinge=float(rv@arm.hinge)
    twist=rotations['lowerarm01.'+s].T@rotations['lowerarm02.'+s]
    tv=R.from_matrix(twist).as_rotvec();roll=float(tv@arm.forearm)
    wrist=rotations['lowerarm02.'+s].T@rotations['wrist.'+s]
    basis=np.column_stack((arm.wrist_bend,arm.palm,np.cross(arm.wrist_bend,arm.palm)))
    local=basis.T@wrist@basis
    flex=np.arctan2(local[2,1],local[1,1]);deviation=np.arctan2(local[0,2],local[0,0])
    fitted=turn(arm.wrist_bend,flex)@turn(arm.palm,deviation)
    errors=dict(elbow_off_axis_rad=float(np.linalg.norm(rv-hinge*arm.hinge)),
                forearm_off_axis_rad=float(np.linalg.norm(tv-roll*arm.forearm)),
                wrist_forbidden_rotation_rad=float(R.from_matrix(wrist@fitted.T).magnitude()))
    return np.r_[shoulder,hinge+arm.bind_elbow,roll,flex,deviation],errors


def audit(episode):
    out=Path(episode);spec=json.loads((out/'execution.json').read_text())['receiver']
    model=mujoco.MjModel.from_xml_path(str(out/'scene.xml'))
    required=['human_'+n+'.'+s for n in ('upperarm02','lowerarm02') for s in ('L','R')]
    if not spec.get('anatomical_arm') or any(mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_BODY,n)<0 for n in required):
        return dict(schema_version=1,passed=False,reason='Legacy unconstrained human arm; anatomical movement is not verified',episode=out.name)
    h=HumanRig(origin=spec['human_origin'],fingers=True,twist_bones=True,body_yaw=np.deg2rad(spec.get('body_yaw_degrees',0)))
    arms={s:AnatomicalArm(h,s) for s in ('L','R')};data=mujoco.MjData(model)
    ids={n:int(model.body('human_'+n).mocapid[0]) for n in h.names}
    coordinates={s:[] for s in arms};positions={s:[] for s in arms};maximum_errors={}
    worst_self=None;maximum_self_penetration=0.;bone_error=0.;pose_error=0.
    fixture_overlap=0.;worst_fixture=None
    human_geoms=np.array([g for g in range(model.ngeom) if model.geom(g).name.startswith('human_') and model.geom_contype[g]],dtype=int)
    fixture_geoms=np.array([g for g in range(model.ngeom) if model.geom(g).name.startswith(('fixture_','food_','jar_','plate_')) and model.geom_contype[g]],dtype=int)
    # Adjacent skin pieces intentionally overlap. Test nonadjacent arm/body pairs.
    pairs=[]
    for s in arms:
        moving=['lowerarm01','lowerarm02','wrist']+[f'finger{k}-{j}' for k in range(1,6) for j in range(1,4)]
        torso=['spine03','spine02','spine01','neck01','head']
        for part in moving:
            for target in torso:
                names=['human_'+part+'.'+s+'_collision','human_'+target+'_collision']
                gids=[mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_GEOM,n) for n in names]
                if min(gids)>=0:pairs.append((gids,names))
    with h5py.File(out/'trajectory.h5') as f:
        times=np.r_[f['time'][:],float(f['terminal_time'][()])]
        for i,t in enumerate(times):
            terminal=i==len(times)-1
            for name in ('qpos','qvel','mocap_pos','mocap_quat'):
                getattr(data,name)[:]=f['terminal_'+name][()] if terminal else f[name][i]
            data.time=float(t);mujoco.mj_forward(model,data)
            p={n:data.mocap_pos[j].copy() for n,j in ids.items()}
            r={n:R.from_quat(data.mocap_quat[j],scalar_first=True).as_matrix() for n,j in ids.items()}
            for s,arm in arms.items():
                q,errors=decode(arm,r);coordinates[s].append(q);positions[s].append(p['wrist.'+s])
                for key,value in errors.items():maximum_errors[key]=max(maximum_errors.get(key,0.),value)
                if np.all(q>=arm.low-1e-8) and np.all(q<=arm.high+1e-8):
                    predicted,rotation=arm.forward(np.clip(q,arm.low,arm.high))
                    pose_error=max(pose_error,float(np.linalg.norm(predicted-p['wrist.'+s])))
                for first,last in [('upperarm01','lowerarm01'),('lowerarm01','wrist')]:
                    nominal=np.linalg.norm(h.head[last+'.'+s]-h.head[first+'.'+s])
                    bone_error=max(bone_error,abs(float(np.linalg.norm(p[last+'.'+s]-p[first+'.'+s]))-nominal))
            # MuJoCo omits fixed-vs-mocap response constraints. Explicit geometry
            # queries are required to detect a human passing through a fixed counter.
            distances=np.linalg.norm(data.geom_xpos[human_geoms,None,:]-data.geom_xpos[fixture_geoms][None,:,:],axis=2)
            near=distances<(model.geom_rbound[human_geoms,None]+model.geom_rbound[fixture_geoms][None,:]+.002)
            for hi,fi in np.argwhere(near):
                g1,g2=int(human_geoms[hi]),int(fixture_geoms[fi])
                depth=max(0.,-float(mujoco.mj_geomDistance(model,data,g1,g2,.003,None)))
                if depth>fixture_overlap:
                    fixture_overlap=depth;worst_fixture=dict(time_s=float(t),geoms=[model.geom(g1).name,model.geom(g2).name])
            for (g1,g2),names in pairs:
                penetration=max(0.,-float(mujoco.mj_geomDistance(model,data,g1,g2,.005,None)))
                if penetration>maximum_self_penetration:
                    maximum_self_penetration=penetration;worst_self=dict(time_s=float(t),geoms=names)
    summaries={};range_ok=True;speed_ok=True;acceleration_ok=True;wrist_speed_ok=True
    for s,values in coordinates.items():
        q=np.asarray(values);velocity=np.diff(q,axis=0)/np.diff(times)[:,None]
        acceleration=np.diff(velocity,axis=0)/np.diff(times[:-1])[:,None]
        speed=float(np.linalg.norm(np.diff(positions[s],axis=0)/np.diff(times)[:,None],axis=1).max())
        deg=np.rad2deg(q);range_ok &= bool(np.all(deg>=LOW_DEG-1e-5) and np.all(deg<=HIGH_DEG+1e-5))
        speed_ok &= bool(abs(velocity).max()<=1.5);acceleration_ok &= bool(abs(acceleration).max()<=12.);wrist_speed_ok &= speed<=.65
        summaries[s]=dict(joints={name:dict(minimum_deg=float(deg[:,j].min()),maximum_deg=float(deg[:,j].max()),low_deg=LOW_DEG[j],high_deg=HIGH_DEG[j]) for j,name in enumerate(COORDINATES)},
                          peak_joint_speed_rad_s=float(abs(velocity).max()),peak_joint_acceleration_rad_s2=float(abs(acceleration).max()),peak_wrist_speed_m_s=speed)
    fixture_contacts=0;fixture_peak=0.;fixture_pairs={};audit_times=[]
    with gzip.open(out/'physics_audit.jsonl.gz','rt') as f:
        for line in f:
            row=json.loads(line);audit_times.append(row['time'])
            for c in row['human_contact_measurements']['contacts']:
                if c['other_category']=='fixture' and c['normal_force_n']>.05:
                    fixture_contacts+=1;fixture_peak=max(fixture_peak,c['normal_force_n']);key=c['human_body']+'|'+c['other_body'];fixture_pairs[key]=fixture_pairs.get(key,0)+1
    coverage=(len(audit_times)==round(times[-1]/model.opt.timestep) and len(audit_times)>0
              and abs(audit_times[-1]-times[-1])<1e-8
              and np.allclose(np.diff(np.r_[0.,audit_times]),model.opt.timestep,atol=1e-8,rtol=0))
    checks=dict(complete_physics_audit=bool(coverage),joint_limits=range_ok,allowed_rotation_axes=max(maximum_errors.values())<1e-6,
                connected_bones=bone_error<1e-6 and pose_error<1e-6,joint_speed=speed_ok,
                joint_acceleration=acceleration_ok,wrist_speed=wrist_speed_ok,
                no_nonadjacent_arm_torso_penetration=maximum_self_penetration<=.003,
                no_human_fixture_contact=fixture_contacts==0,no_human_fixture_overlap=fixture_overlap<=.001)
    files=('scene.xml','trajectory.h5','execution.json','physics_audit.jsonl.gz')
    return dict(schema_version=1,episode=out.name,passed=bool(all(checks.values())),checks=checks,
                scope='Both arms, all saved 50 Hz poses plus terminal; fixture loads at 1 kHz. Local design limits, not population validation.',
                arms=summaries,maximum_axis_errors=maximum_errors,maximum_bone_length_error_m=bone_error,maximum_fk_position_error_m=pose_error,
                maximum_arm_torso_penetration_m=maximum_self_penetration,worst_self_pair=worst_self,
                maximum_human_fixture_penetration_m=fixture_overlap,worst_fixture_pair=worst_fixture,
                human_fixture_contact_samples=fixture_contacts,human_fixture_peak_n=fixture_peak,human_fixture_pairs=fixture_pairs,
                human_review='pending',artifact_sha256={n:hashlib.sha256((out/n).read_bytes()).hexdigest() for n in files})


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('episode',type=Path);args=parser.parse_args()
    result=audit(args.episode);(args.episode/'human_motion_checks.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
    raise SystemExit(0 if result['passed'] else 1)
