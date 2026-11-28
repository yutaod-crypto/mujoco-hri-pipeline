"""Plan a slow, feet-fixed body adjustment and wrist-supported pregrasp reach."""
import argparse,json
from pathlib import Path
import mujoco,numpy as np
from scipy.optimize import least_squares
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation as R
from hri_benchmark.arm_posture import ARM_JOINTS,elbow_geometry
from hri_benchmark.floating_base import robot_bodies
from hri_benchmark.joint_roles import fit_pose_frame,transport_reach,smooth_fraction
from hri_benchmark.hand_control import SUFFIXES,W01Controller
from hri_benchmark.floating_reference import bind_reference


def design(study,source,output):
    study,source,output=map(Path,(study,source,output));output.mkdir(exist_ok=False,parents=True)
    m=mujoco.MjModel.from_xml_path(str(study/'scene.xml'));d=mujoco.MjData(m)
    initial=np.load(study/'initial_standing.npz')
    for k in ('qpos','mocap_pos','mocap_quat'):getattr(d,k)[:]=initial[k]
    q0=d.qpos.copy();mujoco.mj_forward(m,d)
    root=m.body('pelvis').id;feet=[m.body(s+'_ankle_roll_link').id for s in ('left','right')]
    footp=d.xpos[feet].copy();footr=d.xmat[feet].reshape(2,3,3).copy()
    footg=[g for g in range(m.ngeom)if m.geom_bodyid[g] in feet and m.geom_type[g]==2 and (m.geom_contype[g]or m.geom_conaffinity[g])]
    support=ConvexHull(d.geom_xpos[footg,:2]).equations
    legnames=[s+'_'+n+'_joint'for s in ('left','right')for n in ('hip_pitch','hip_roll','hip_yaw','knee','ankle_pitch','ankle_roll')]
    legs=np.array([m.joint(n).id for n in legnames]);lqa=m.jnt_qposadr[legs]
    aids=[m.joint('left_'+n+'_joint').id for n in ARM_JOINTS];qa=m.jnt_qposadr[aids];palm=m.body('left_hand_C_MC').id
    goal=json.loads((study/'wrist_probe.json').read_text());pgoal=np.array(goal['goal_position']);rgoal=R.from_quat(goal['goal_quaternion_wxyz'],scalar_first=True).as_matrix()
    lo,hi=m.jnt_range[aids,0]+.012,m.jnt_range[aids,1]-.012
    lo[1]=.02;lo[2]=np.radians(-60);hi[2]=np.radians(60);hi[3]=.65
    waist=m.joint('waist_pitch_joint').qposadr[0]
    rot0=R.from_quat(q0[3:7],scalar_first=True)
    def body_reference(u,seed):
        d.qpos[:]=q0;d.qpos[:3]+=[-.015*u,.005*u,-.008*u]
        d.qpos[3:7]=(R.from_euler('z',np.radians(8)*u)*rot0).as_quat(scalar_first=True)
        d.qpos[waist]=.06*u
        def residual(q):
            d.qpos[lqa]=q;mujoco.mj_kinematics(m,d)
            return np.concatenate([np.r_[50*(d.xpos[b]-footp[i]),5*R.from_matrix(footr[i]@d.xmat[b].reshape(3,3).T).as_rotvec()]for i,b in enumerate(feet)])
        fit=least_squares(residual,seed,bounds=(m.jnt_range[legs,0]+.01,m.jnt_range[legs,1]-.01),max_nfev=70,gtol=1e-10,xtol=1e-10,ftol=1e-10)
        if np.linalg.norm(fit.fun)>1e-5:raise ValueError('Stationary-foot reference cannot be fitted')
        d.qpos[lqa]=fit.x;return d.qpos.copy()
    end=body_reference(1,q0[lqa])
    def fk(q):
        d.qpos[:]=end;d.qpos[qa]=q;mujoco.mj_kinematics(m,d)
        return d.xpos[palm].copy(),d.xmat[palm].reshape(3,3).copy()
    weights=[1,1,1,1,.067,.067,.067]
    qend,evidence=fit_pose_frame(pgoal,rgoal,q0[qa],q0[qa],lo,hi,fk,active_indices=range(7),max_evaluations=150,posture_weights=weights,continuity_weights=weights)
    if not evidence['kinematic_passed']:raise ValueError('Wrist-supported grasp frame is unreachable')
    u=np.linspace(0,1,121);arm=transport_reach(q0[qa],qend,u,alignment_start=0)
    plan=json.loads((source/'turn_plan.json').read_text());r=[x for x in plan['path']if x['phase']=='left_ready']
    fingerqa=[m.joint('left_'+n).qposadr[0]for n in SUFFIXES];hand=W01Controller(m,'left')
    bodyset=set(robot_bodies(m));robotgeom={g for g in range(m.ngeom)if m.geom_bodyid[g]in bodyset};floor=m.geom('floor').id
    rows=[];collisions=[];minimum_margin=1.;max_elevation=0.;minimum_bend=180.;max_palm_deviation=0.;last=q0[lqa]
    for i,x in enumerate(u):
        q=body_reference(x,last);last=q[lqa].copy();q[qa]=arm[i]
        q[fingerqa]=(1-x)*np.array(r[0]['hands']['left'])+x*np.array(r[-1]['hands']['left'])
        if np.max(abs(hand.clip(q[fingerqa])-q[fingerqa]))>1e-5:raise ValueError('Finger preshape violates coupled hand limits')
        d.qpos[:]=q;mujoco.mj_forward(m,d)
        margin=float(np.min(-(support[:,:2]@d.subtree_com[root,:2]+support[:,2])));minimum_margin=min(minimum_margin,margin)
        for c in d.contact:
            g1,g2=int(c.geom1),int(c.geom2)
            if g1 not in robotgeom and g2 not in robotgeom:continue
            if floor in (g1,g2) and (g1 in footg or g2 in footg):continue
            names=[m.body(int(m.geom_bodyid[g])).name for g in (g1,g2)]
            same_hand=any(all(n.startswith(tuple(s+'_'+f for f in ('thumb','index','middle','ring','pinky','hand'))) for n in names) for s in ('left','right'))
            if not same_hand and c.dist<-.0001:collisions.append(dict(sample=i,bodies=names,penetration_m=-float(c.dist)))
        s,e,w=[d.xpos[m.body('left_'+n+'_link').id]for n in ('shoulder_yaw','elbow','wrist_pitch')]
        bend=float(np.degrees(elbow_geometry(s,e,w)['bend_rad']));minimum_bend=min(minimum_bend,bend)
        elevation=float(np.degrees(np.arccos(np.clip(-(e-s)[2]/np.linalg.norm(e-s),-1,1))));max_elevation=max(max_elevation,elevation)
        rows.append(q)
    # Smooth, continuous movement: one initial balance observation, reach, brief
    # endpoint observation, then empty-hand retreat along the screened path.
    time=np.arange(0,13.01,.01);rows=np.array(rows);traj=[]
    for t in time:
        x=0 if t<.5 else float(smooth_fraction((t-.5)/6)) if t<6.5 else 1 if t<7 else 1-float(smooth_fraction((t-7)/6))
        q=np.array([np.interp(x,u,rows[:,j])for j in range(m.nq)]);mujoco.mj_normalizeQuat(m,q);traj.append(q)
    traj=np.array(traj)
    report=dict(geometry_passed=not collisions and minimum_margin>.005,scope='free pregrasp reach and empty-hand return; no object pickup',
                endpoint_fit=evidence,minimum_com_margin_m=minimum_margin,minimum_elbow_bend_deg=minimum_bend,
                maximum_upper_arm_elevation_deg=max_elevation,peak_shoulder_yaw_deg=float(np.degrees(abs(arm[:,2]).max())),
                endpoint_arm_rad=qend.tolist(),old_pregrasp_arm_rad=goal['existing_pregrasp'],collisions=collisions,
                base_translation_goal_m=[-.015,.005,-.008],base_yaw_goal_deg=8,waist_pitch_goal_rad=.06,
                maximum_commanded_joint_speed_rad_s=float(abs(np.diff(traj[:,m.jnt_qposadr[m.actuator_trnid[:,0]]],axis=0)).max()/.01),
                physical_admission=False,human_review='pending')
    np.savez(output/'reference.npz',time=time,qpos=traj)
    report['bindings']=bind_reference(study,output/'reference.npz')
    (output/'report.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2));return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('study');p.add_argument('source');p.add_argument('output');a=p.parse_args();r=design(a.study,a.source,a.output);raise SystemExit(0 if r['geometry_passed']else 2)
