"""Rebuild the G1 bimanual placement suffix from a compatible measured checkpoint.

The plate goal is retained. Only a scratch state is changed while planning.
Geometry admission does not certify physical or moving-human success.
"""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import mujoco
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from hri_benchmark.arm_posture import ARM_JOINTS
from hri_benchmark.hand_control import W01Controller
from hri_benchmark.floating_base import robot_bodies
from hri_benchmark.motion_reference import reanchor_suffix, reference_rate_check
from hri_benchmark.object_frames import measured_grasp_frames, effector_targets
from hri_benchmark.pose_contract import lowered_points
from hri_benchmark.joint_roles import smooth_fraction, transport_retreat


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def plan(study, checkpoint, reference, output):
    study,checkpoint,reference,out=map(Path,(study,checkpoint,reference,output))
    certificate=json.loads((reference/'admission.json').read_text())
    if certificate['scene_sha256']!=sha(study/'scene.xml'):
        raise ValueError('Reference and study model must match')
    parent_report=json.loads((checkpoint.parent/'report.json').read_text())
    if parent_report['scene_sha256']!=sha(study/'scene.xml'):
        raise ValueError('Checkpoint and study model must match')
    m=mujoco.MjModel.from_xml_path(str(study/'scene.xml'));d=mujoco.MjData(m)
    cached=np.load(checkpoint)
    completed=[event for event in parent_report['events']if event['phase']=='dual_carry']
    if not completed or abs(float(cached['time'])-completed[-1]['completed_at'])>1e-7:
        raise ValueError('This placement adapter requires the completed dual_carry checkpoint')
    if cached['integration'].shape!=(mujoco.mj_stateSize(m,mujoco.mjtState.mjSTATE_INTEGRATION),):
        raise ValueError('Incompatible integration checkpoint')
    mujoco.mj_setState(m,d,cached['integration'],mujoco.mjtState.mjSTATE_INTEGRATION)
    mujoco.mj_forward(m,d);initial=d.qpos.copy();sides=('left','right')
    arms={s:np.array([m.joint(s+'_'+n+'_joint').id for n in ARM_JOINTS])for s in sides}
    qa={s:m.jnt_qposadr[j]for s,j in arms.items()};hands={s:W01Controller(m,s)for s in sides}
    palms={s:m.body(s+'_hand_C_MC').id for s in sides}
    waist=[m.joint('waist_'+axis+'_joint').id for axis in ('yaw','pitch')]
    joints=np.r_[arms['left'],arms['right'],waist];active=m.jnt_qposadr[joints]
    low=m.jnt_range[joints,0]+.001;high=m.jnt_range[joints,1]-.001
    for k in (0,7):low[k+2]=np.radians(-80);high[k+2]=np.radians(80);high[k+3]=.8
    low[1]=0.;high[8]=0.;low[-2:]=initial[active[-2:]]-[.2,.4];high[-2:]=initial[active[-2:]]+[.2,.4]
    plate=m.body('dish_returned_plate').id;object_qa=m.joint('dish_returned_plate_free').qposadr[0]
    start_p=d.xpos[plate].copy();start_r=d.xmat[plate].reshape(3,3).copy()
    frames=measured_grasp_frames(m,d,'dish_returned_plate',
                                {s:s+'_hand_C_MC' for s in sides})
    closed=np.load(reference/'right_close.npz')['qpos'][-1]
    opened=np.load(reference/'dual_release.npz')['qpos'][-1]
    weights=np.array([1,1,1,1,.067,.067,.067]*2+[1,1])

    def fit(base, positions, rotations, seed, strict=False, selected=None):
        selected=np.arange(len(active)) if selected is None else np.asarray(selected)
        def expand(values):
            x=seed.copy();x[selected]=values;return x
        def residual(x):
            d.qpos[:]=base;d.qpos[active]=x;mujoco.mj_kinematics(m,d)
            return np.concatenate([np.r_[40*(d.xpos[palms[s]]-positions[s]),4*Rotation.from_matrix(rotations[s]@d.xmat[palms[s]].reshape(3,3).T).as_rotvec()]for s in sides]+[.01*weights*(x-seed)])
        tol=1e-10 if strict else 1e-9
        result=least_squares(lambda x:residual(expand(x)),np.clip(seed[selected],low[selected]+1e-8,high[selected]-1e-8),bounds=(low[selected],high[selected]),max_nfev=150 if strict else 100,gtol=tol,ftol=tol,xtol=tol)
        fitted=expand(result.x);residual(fitted)
        errors={s:dict(position=float(np.linalg.norm(d.xpos[palms[s]]-positions[s])),angle=float(Rotation.from_matrix(rotations[s]@d.xmat[palms[s]].reshape(3,3).T).magnitude()))for s in sides}
        q=base.copy();q[active]=fitted;return q,errors

    cart=np.array(certificate['goal_cart']);goal_r=Rotation.from_euler('z',np.arctan2(start_r[1,0],start_r[0,0])).as_matrix()
    nodes=[('dual_lower_cart',2.5,[1,1]),('dual_release',1.2,[0,0]),('left_clear_cart',.8,[0,0]),('right_clear_cart',1.2,[0,0]),('both_withdraw',5.,[0,0])]
    last=initial.copy()
    for h in hands.values():last[h.qa]=closed[h.qa]
    previous_p=start_p;previous_r=start_r;previous_close=np.ones(2);rows=[];ends=[];elapsed=0.;failures=[]
    for name,duration,closing in nodes:
        begin=last.copy();d.qpos[:]=begin;mujoco.mj_kinematics(m,d)
        fixed_p={s:d.xpos[b].copy()for s,b in palms.items()};fixed_r={s:d.xmat[b].reshape(3,3).copy()for s,b in palms.items()}
        if name=='left_clear_cart':
            clear_p=fixed_p['left']+goal_r@[-.048,-.036,0]+[0,0,.020]
            d.qpos[qa['left'][-1]]-=.3;mujoco.mj_kinematics(m,d);clear_r=d.xmat[palms['left']].reshape(3,3).copy()
        if name=='both_withdraw':
            # Reuse the adapter's explicitly screened endpoint, never infer
            # "lowered" from an arbitrary elbow-angle preset.
            rest=np.load(reference/'both_withdraw.npz')['qpos'][-1]
            parked={s:transport_retreat(begin[qa[s]],rest[qa[s]],np.linspace(0,1,81))for s in sides}
            clearance_positions={s:position.copy()for s,position in fixed_p.items()}
        if name=='right_clear_cart':
            outward=fixed_p['right']-cart;outward[2]=0;outward/=np.linalg.norm(outward)
        for k,u in enumerate(np.linspace(0,1,81)):
            a=float(smooth_fraction(u));obj=previous_p+a*(cart-previous_p)
            rotation=Rotation.from_rotvec(a*Rotation.from_matrix(goal_r@previous_r.T).as_rotvec()).as_matrix()@previous_r
            q=begin.copy();errors={}
            if name=='dual_lower_cart':
                targets=effector_targets(obj,rotation,frames)
                q,errors=fit(q,{s:targets[s][0]for s in sides},{s:targets[s][1]for s in sides},last[active],True)
            elif name=='left_clear_cart':
                positions=fixed_p.copy();rotations=fixed_r.copy();positions['left']=fixed_p['left']+a*(clear_p-fixed_p['left'])
                rotations['left']=Rotation.from_rotvec(float(smooth_fraction((u-.2)/.8))*Rotation.from_matrix(clear_r@fixed_r['left'].T).as_rotvec()).as_matrix()@fixed_r['left']
                q,errors=fit(q,positions,rotations,last[active])
            elif name=='both_withdraw':
                for s in sides:q[qa[s]]=parked[s][k]
            elif name=='right_clear_cart':
                positions=fixed_p.copy()
                positions['right']=fixed_p['right']+.05*a*outward+np.array([0,0,.012])*float(smooth_fraction((u-.7)/.3))
                q,errors=fit(q,positions,fixed_r,last[active],True,selected=np.arange(7,14))
            for side,e in errors.items():
                if e['position']>.0005 or e['angle']>.003:failures.append(dict(phase=name,side=side,fraction=float(u),fit=e))
            close=previous_close+a*(np.array(closing)-previous_close)
            for i,h in enumerate(hands.values()):q[h.qa]=opened[h.qa]+close[i]*(closed[h.qa]-opened[h.qa])
            if not rows or k:rows.append(dict(time=elapsed+u*duration,qpos=q.copy(),position=obj,rotation=rotation,closed=close,phase=name))
            last=q
        elapsed+=duration;ends.append(elapsed);previous_p=cart;previous_r=goal_r;previous_close=np.array(closing)
    times=np.array([r['time']for r in rows]);qpos=np.array([r['qpos']for r in rows]);current=initial.copy();velocity=cached['qvel'].copy()
    for h in hands.values():current[h.qa]=qpos[0,h.qa];velocity[m.jnt_dofadr[h.jids]]=0.
    qpos=reanchor_suffix(m,times,qpos,current,velocity,blend_s=.5)
    robot=set(robot_bodies(m));floor=m.geom('floor').id;cart_geom=m.geom('fixture_cart_top').id
    for i,q in enumerate(qpos):
        d.qpos[:]=q;d.qpos[object_qa:object_qa+3]=rows[i]['position'];d.qpos[object_qa+3:object_qa+7]=Rotation.from_matrix(rows[i]['rotation']).as_quat(scalar_first=True)
        mujoco.mj_forward(m,d)
        for c in d.contact:
            geoms=[int(c.geom1),int(c.geom2)];bodies=m.geom_bodyid[geoms];names=[m.body(int(b)).name for b in bodies]
            if not any(b in robot or b==plate for b in bodies)or floor in geoms:continue
            if plate in bodies and cart_geom in geoms:continue
            # Contact is expected during opening/separation. Physical force and
            # zero-load transition gates remain mandatory; the later free-arm
            # lowering must be geometrically clear of the released object.
            if plate in bodies and any(b in robot for b in bodies) and rows[i]['phase'] in ('dual_lower_cart','dual_release','left_clear_cart','right_clear_cart'):continue
            same=any(all(n.startswith(tuple(s+'_'+f for f in ('hand','thumb','index','middle','ring','pinky')))for n in names)for s in sides)
            if not same and c.dist<-.0005:failures.append(dict(time_s=float(times[i]),bodies=names,penetration_m=-float(c.dist)))
    idle_pose=None;contract=certificate.get('idle_pose_contract')
    if contract:
        idle_pose=lowered_points({s:d.xpos[b].copy()for s,b in palms.items()},clearance_positions,
            maximum_heights=contract['maximum_palm_height_m'],minimum_drop=contract['minimum_drop_from_clearance_m'])
        if not idle_pose['passed']:failures.append(dict(reason='idle_pose_contract',measurement=idle_pose))
    out.mkdir(parents=True,exist_ok=False);phases=[]
    for (name,duration,_),start,end in zip(nodes,np.r_[0,ends[:-1]],ends):
        grid=np.linspace(start,end,round(duration/.01)+1)
        Q=np.column_stack([np.interp(grid,times,qpos[:,j])for j in range(m.nq)])
        P=np.column_stack([np.interp(grid,times,np.array([r['position']for r in rows])[:,j])for j in range(3)])
        B=np.column_stack([np.interp(grid,times,np.array([Rotation.from_matrix(r['rotation']).as_quat(scalar_first=True)for r in rows])[:,j])for j in range(4)])
        Q[:,object_qa:object_qa+3]=P;Q[:,object_qa+3:object_qa+7]=B
        for row in Q:mujoco.mj_normalizeQuat(m,row)
        C=np.column_stack([np.interp(grid,times,np.array([r['closed']for r in rows])[:,j])for j in range(2)])
        rates=reference_rate_check(m,grid,Q,dict.fromkeys(m.jnt_dofadr[np.r_[arms['left'],arms['right']]].tolist(),3.))
        if not rates['passed']:failures.append(dict(phase=name,rates=rates))
        np.savez_compressed(out/(name+'.npz'),time=grid-start,qpos=Q,closed=C,object_position=P,object_quaternion=B)
        phases.append(dict(name=name,duration_s=duration,kind='measured_object_frame_placement'))
    (out/'phases.json').write_text(json.dumps(phases,indent=2))
    report=dict(geometry_passed=not failures,physical_admission=False,failures=failures,checkpoint_sha256=sha(checkpoint),scene_sha256=sha(study/'scene.xml'),goal_cart=cart.tolist(),measured_hand_frames={s:{k:v.tolist()for k,v in frame.items()}for s,frame in frames.items()},contact_scope='Hand/object contact permitted during loaded placement, opening and separation; physical force limits and zero-load gates still required. Free-arm lowering screened against released object.')
    report['idle_pose']=idle_pose
    (out/'geometry_report.json').write_text(json.dumps(report,indent=2))
    (out/'admission.json').write_text(json.dumps(dict(geometry_passed=not failures,scene_sha256=sha(study/'scene.xml'),goal_cart=cart.tolist(),idle_pose_contract=certificate.get('idle_pose_contract'),files={f.name:sha(f)for f in out.iterdir()if f.is_file()},scope='Local geometric proposal; live moving-human and physical continuation required'),indent=2))
    print(json.dumps(report,indent=2));return report


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('study');parser.add_argument('checkpoint');parser.add_argument('--reference',required=True);parser.add_argument('--output',required=True)
    args=parser.parse_args();result=plan(args.study,args.checkpoint,args.reference,args.output)
    raise SystemExit(0 if result['geometry_passed']else 2)
