"""Paired measured reach comparison; no trajectory or video speed alteration."""
import argparse,json,hashlib,gzip
from pathlib import Path
import numpy as np,h5py,mujoco
from scipy.spatial.transform import Rotation
from hri_benchmark.motion_quality import path_shape
from hri_benchmark.arm_posture import ARM_JOINTS,elbow_geometry


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def segment(episode,start,end,phase):
    measures=json.loads((episode/'measurements.json').read_text());m=mujoco.MjModel.from_xml_path(str(episode/'scene.xml'));d=mujoco.MjData(m)
    qa=[m.joint('left_'+n+'_joint').qposadr[0]for n in ARM_JOINTS];pa=m.body('left_hand_C_MC').id;bids=[m.body('left_'+n+'_link').id for n in ('shoulder_yaw','elbow','wrist_pitch')];torso=m.body('torso_link').id
    with h5py.File(episode/'trajectory.h5')as f:
        times=f['time'][:];indices=np.flatnonzero((times>=start-1e-8)&(times<=end+1e-8));phases=np.array([row['phase']for row in measures]);reach=np.flatnonzero(np.isin(phases, ['left_ready','left_lower','left_insert']) if phase=='approach_to_close' else phases==phase)
        if len(reach)<3:raise ValueError('Missing phase')
        # Include first state of next phase to measure the completed approach.
        reach=np.unique(np.r_[reach,min(reach[-1]+1,len(times)-1)]);q=f['qpos'][reach][:,qa];qv=f['qvel'][reach][:,m.jnt_dofadr[[m.joint('left_'+n+'_joint').id for n in ARM_JOINTS]]];points=[];bends=[];elevations=[];rotations=[]
        for row in f['qpos'][reach]:
            d.qpos[:]=row;mujoco.mj_kinematics(m,d);s,e,w=d.xpos[bids];points.append(d.xpos[pa].copy());rotations.append(d.xmat[pa].reshape(3,3).copy());bends.append(np.degrees(elbow_geometry(s,e,w)['bend_rad']));u=e-s;elevations.append(np.degrees(np.arccos(np.clip(u@(-d.xmat[torso].reshape(3,3)[:,2])/np.linalg.norm(u),-1,1))))
        dt=np.diff(times[reach]);v=np.diff(np.array(points),axis=0)/dt[:,None];acc=np.diff(qv,axis=0)/dt[:,None]
        result=dict(phase=phase,phase_start_s=float(times[reach[0]]),phase_end_s=float(times[reach[-1]]),duration_s=float(times[reach[-1]]-times[reach[0]]),hand_path=path_shape(points),minimum_elbow_bend_deg=float(min(bends)),maximum_upper_arm_elevation_deg=float(max(elevations)),peak_wrist_pitch_yaw_deg=float(np.degrees(abs(q[:,5:7]).max())),peak_arm_speed_rad_s=float(abs(qv).max()),joint_acceleration_rms_rad_s2=float(np.sqrt(np.mean(acc**2))),peak_palm_speed_m_s=float(np.linalg.norm(v,axis=1).max()),state_count=len(reach),clip_start_s=float(times[indices[0]]),clip_end_s=float(times[indices[-1]]),clip_state_count=len(indices))
        travel=np.degrees(abs(np.diff(q,axis=0)).sum(axis=0))
        result.update(joint_travel_deg=dict(zip(ARM_JOINTS,travel.tolist())),wrist_roll_travel_deg=float(travel[4]),
                      wrist_roll_reversal_excess_deg=float(travel[4]-np.degrees(abs(q[-1,4]-q[0,4]))),
                      peak_shoulder_yaw_deg=float(np.degrees(abs(q[:,2]).max())),
                      palm_rotation_travel_deg=float(sum(np.degrees(Rotation.from_matrix(b@a.T).magnitude())for a,b in zip(rotations,rotations[1:]))))
    return result


def compare(baseline,candidate,out):
    baseline=Path(baseline);candidate=Path(candidate);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    oldreport=json.loads((baseline/'report.json').read_text());newreport=json.loads((candidate/'report.json').read_text());replay=json.loads((candidate/'replay_report.json').read_text())
    if not oldreport['component_passed']or not newreport['local_segment_passed']or not replay['passed']:raise ValueError('Need verified baseline and passing replayed new local data')
    if sha(baseline/'scene.xml')!=sha(candidate/'scene.xml'):raise ValueError('Scene changed')
    measures=json.loads((baseline/'measurements.json').read_text());start=newreport['start_time_s'];oldend=next(x['time_s']for x in json.loads((baseline/'events.json').read_text())if x['event']=='left_carry')
    with h5py.File(baseline/'trajectory.h5')as a,h5py.File(candidate/'trajectory.h5')as b:
        j=int(np.argmin(abs(a['time'][:]-start)));initial={k:float(np.max(abs(a[k][j]-b[k][0]),initial=0))for k in ('qpos','qvel','ctrl_before_command','mocap_pos','mocap_quat')}
    if max(initial.values())>1e-9:raise ValueError('Not a matched physical starting state')
    metrics={name:segment(path,start,finish,'left_ready')for name,path,finish in [('baseline',baseline,oldend),('new',candidate,newreport['end_time_s'])]}
    contact_rows=0;forbidden=0;max_force=0.;terminal=None
    with gzip.open(candidate/'physics_audit.jsonl.gz','rt')as f:
        for line in f:
            r=json.loads(line);contact_rows+=1;p=r['plate'];forbidden+=len(p['forbidden_contacts']);max_force=max(max_force,max(sum(h['finger_force_n'].values())for h in p['hands'].values()));terminal=p
    if terminal is None:raise ValueError('Missing physical audit')
    checks=dict(same_scene=True,same_start_state=max(initial.values())<1e-9,new_local_trial_passed=True,new_fresh_control_replay=True,no_forbidden_contacts=forbidden==0,plate_lifted=terminal['lift_m']>=.08,plate_not_table_supported=not terminal['support_geoms'],plate_tilt_below_12_deg=terminal['tilt_deg']<12,contact_force_below_25_n=max_force<=25)
    a,b=metrics['baseline'],metrics['new'];result=dict(passed=all(checks.values()),scope='Paired pregrasp approach and physical pickup only; one nominal start, no new full handover or locomotion result',changed_phase='left_ready',checks=checks,initial_state_errors=initial,metrics=metrics,delta=dict(hand_path_reduction_percent=100*(1-b['hand_path']['length_m']/a['hand_path']['length_m']),duration_change_s=b['duration_s']-a['duration_s'],wrist_bend_change_deg=b['peak_wrist_pitch_yaw_deg']-a['peak_wrist_pitch_yaw_deg']),physical=dict(audit_rows=contact_rows,forbidden_contacts=forbidden,peak_force_n=max_force,terminal_plate_lift_m=terminal['lift_m'],terminal_plate_tilt_deg=terminal['tilt_deg']),limitations=['Local checkpoint continuation, not a from-reset task execution','One nominal comparison; not a success-rate or generalization claim','Shorter approach uses more wrist bend and takes longer; not an overall naturalness improvement','Receiver preparation, carrying posture and withdrawal still require redesign'],human_review='pending',artifact_sha256={name:{f:sha(path/f)for f in ('scene.xml','trajectory.h5','actions.json','measurements.json')}for name,path in [('baseline',baseline),('new',candidate)]})
    oldplan=json.loads((baseline/'turn_plan.json').read_text());newplan=json.loads((candidate/'turn_plan.json').read_text())
    completed={'left_ready','left_lower','left_insert','left_close','left_lift'}
    result['changed_phases']=[name for name in sorted(completed) if [r for r in oldplan['path']if r['phase']==name]!=[r for r in newplan['path']if r['phase']==name]]
    result.pop('changed_phase',None)
    result['approach_to_close']={name:segment(path,start,finish,'approach_to_close')for name,path,finish in [('baseline',baseline,oldend),('new',candidate,newreport['end_time_s'])]}
    result['limitations']=['Local checkpoint continuation, not a from-reset task execution','One nominal comparison; not a success-rate or generalization claim','Metrics quantify motion; naturalness still requires visual review','Receiver preparation, carrying posture and withdrawal still require redesign']
    (out/'comparison.json').write_text(json.dumps(result,indent=2));print(json.dumps({k:v for k,v in result.items()if k!='artifact_sha256'},indent=2));return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('baseline');p.add_argument('candidate');p.add_argument('output');a=p.parse_args();compare(a.baseline,a.candidate,a.output)
