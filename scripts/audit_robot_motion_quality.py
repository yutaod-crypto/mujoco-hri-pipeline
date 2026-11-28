"""Audit complete recorded hand paths; physical success is a separate result."""
import argparse,hashlib,json
from pathlib import Path
import h5py,mujoco,numpy as np
from hri_benchmark.arm_posture import ARM_JOINTS,elbow_geometry
from hri_benchmark.motion_quality import path_shape,detour_flag


def audit(episode,output):
    p=Path(episode);m=mujoco.MjModel.from_xml_path(str(p/'scene.xml'));d=mujoco.MjData(m)
    measures=json.loads((p/'measurements.json').read_text());phases=np.array([v['phase']for v in measures]);reports=[];issues=[];posture_flags=[]
    with h5py.File(p/'trajectory.h5')as f:
        times=f['time'][:];qpos=f['qpos'][:]
        if len(phases)!=len(times) or len(times)<2 or np.any(np.diff(times)<=0):raise ValueError('Complete ordered phase/state clock required')
        torso=m.body('torso_link').id
        for side in ('left','right'):
            qa=[m.joint(side+'_'+n+'_joint').qposadr[0]for n in ARM_JOINTS]
            bids=[m.body(side+'_'+n+'_link').id for n in ('shoulder_yaw','elbow','wrist_pitch')];palm=m.body(side+'_hand_C_MC').id
            points=[];bends=[];elevations=[]
            for row in qpos:
                d.qpos[:]=row;mujoco.mj_kinematics(m,d);s,e,w=d.xpos[bids];upper=e-s
                points.append(d.xpos[palm].copy());bends.append(np.degrees(elbow_geometry(s,e,w)['bend_rad']))
                elevations.append(np.degrees(np.arccos(np.clip(upper@(-d.xmat[torso].reshape(3,3)[:,2])/np.linalg.norm(upper),-1,1))))
            points=np.array(points);bends=np.array(bends);elevations=np.array(elevations)
            # Contiguous intervals, not all occurrences of a repeated phase pooled.
            breaks=np.r_[0,np.flatnonzero(phases[1:]!=phases[:-1])+1,len(phases)]
            for start,end in zip(breaks[:-1],breaks[1:]):
                if end-start<2:continue
                span=slice(start,end);phase=str(phases[start]);shape=path_shape(points[span]);j=qpos[span][:,qa][::5]
                reversal=np.degrees(np.maximum(0,np.abs(np.diff(j,axis=0)).sum(axis=0)-np.abs(j[-1]-j[0])))
                row=dict(side=side,phase=phase,start_time_s=float(times[start]),end_time_s=float(times[end-1]),hand_path=shape,minimum_elbow_bend_deg=float(bends[span].min()),maximum_upper_arm_elevation_deg=float(elevations[span].max()),joint_reversal_excess_deg=dict(zip(ARM_JOINTS,reversal.tolist())))
                reports.append(row)
                if detour_flag(shape):issues.append(dict(side=side,phase=phase,reason='large_hand_detour',**shape))
                if row['minimum_elbow_bend_deg']<20:posture_flags.append(dict(side=side,phase=phase,reason='near_straight_elbow',value_deg=row['minimum_elbow_bend_deg']))
                if row['maximum_upper_arm_elevation_deg']>100:posture_flags.append(dict(side=side,phase=phase,reason='high_upper_arm',value_deg=row['maximum_upper_arm_elevation_deg']))
                if reversal.max()>40:posture_flags.append(dict(side=side,phase=phase,reason='large_joint_reversal',value_deg=float(reversal.max())))
    checks=dict(complete_phase_state_clock=True,no_large_hand_detours=not issues)
    result=dict(passed=all(checks.values()),checks=checks,scope='Engineering path-quality gate; not human naturalness acceptance',thresholds=dict(detour_ratio=1.8,minimum_excess_m=.08,elbow_warning_deg=20,upper_arm_warning_deg=100,reversal_warning_deg=40),issues=issues,posture_flags=posture_flags,phases=reports,human_review='pending',artifact_sha256={n:hashlib.sha256((p/n).read_bytes()).hexdigest()for n in ('scene.xml','trajectory.h5','measurements.json')})
    Path(output).write_text(json.dumps(result,indent=2));print(json.dumps(dict(passed=result['passed'],issues=issues,posture_flags=posture_flags),indent=2));return result


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('episode');parser.add_argument('output');args=parser.parse_args()
    raise SystemExit(0 if audit(args.episode,args.output)['passed'] else 1)
