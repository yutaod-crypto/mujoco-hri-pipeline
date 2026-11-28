"""Measure the complete floating arm motion; do not certify human naturalness."""
import argparse
import hashlib
import json
import tempfile
from pathlib import Path
import h5py
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
from hri_benchmark.arm_posture import ARM_JOINTS, elbow_geometry
from hri_benchmark.motion_quality import path_shape, detour_flag


def audit(study, name):
    p=Path(study);out=p/name
    from replay_example import relocate
    with tempfile.TemporaryDirectory(prefix='hri-motion-audit-') as folder:
        scene=Path(folder)/'scene.xml';relocate(p/'scene.xml',scene)
        m=mujoco.MjModel.from_xml_path(str(scene))
    d=mujoco.MjData(m)
    with h5py.File(out/'trajectory.h5') as f:
        index=np.arange(0,len(f['time']),20)
        times=f['time'][index];q=f['qpos'][index];v=f['qvel'][index]
        phases=f['phase'][index].astype(str)
        final=f['terminal_qpos'][:]
    torso=m.body('torso_link').id;rows=[];flags=[];arms={}
    breaks=np.r_[0,np.flatnonzero(phases[1:]!=phases[:-1])+1,len(phases)]
    for side in ('left','right'):
        joints=[m.joint(side+'_'+n+'_joint').id for n in ARM_JOINTS]
        qa=m.jnt_qposadr[joints];va=m.jnt_dofadr[joints]
        bids=[m.body(side+'_'+n+'_link').id for n in ('shoulder_yaw','elbow','wrist_pitch')]
        palm=m.body(side+'_hand_C_MC').id;points=[];bends=[];elevations=[]
        for state in q:
            d.qpos[:]=state;mujoco.mj_kinematics(m,d);s,e,w=d.xpos[bids];upper=e-s
            points.append(d.xpos[palm].copy());bends.append(np.degrees(elbow_geometry(s,e,w)['bend_rad']))
            elevations.append(np.degrees(np.arccos(np.clip(upper@(-d.xmat[torso].reshape(3,3)[:,2])/np.linalg.norm(upper),-1,1))))
        points=np.array(points);bends=np.array(bends);elevations=np.array(elevations)
        arms[side]=dict(minimum_elbow_bend_deg=float(bends.min()),maximum_upper_arm_elevation_deg=float(elevations.max()),
            joint_range_deg={n:[float(np.degrees(q[:,j].min())),float(np.degrees(q[:,j].max()))]for n,j in zip(ARM_JOINTS,qa)},
            peak_joint_speed_rad_s=dict(zip(ARM_JOINTS,np.abs(v[:,va]).max(axis=0).tolist())),
            final_arm_coordinates_rad=final[qa].tolist())
        for start,end in zip(breaks[:-1],breaks[1:]):
            if end-start<2:continue
            shape=path_shape(points[start:end]);phase=str(phases[start])
            row=dict(side=side,phase=phase,start_s=float(times[start]),end_s=float(times[end-1]),
                hand_path=shape,minimum_elbow_bend_deg=float(bends[start:end].min()),
                maximum_upper_arm_elevation_deg=float(elevations[start:end].max()))
            rows.append(row)
            if detour_flag(shape):flags.append(dict(side=side,phase=phase,reason='large_hand_detour'))
            if row['minimum_elbow_bend_deg']<20:flags.append(dict(side=side,phase=phase,reason='near_straight_elbow'))
            if row['maximum_upper_arm_elevation_deg']>100:flags.append(dict(side=side,phase=phase,reason='high_upper_arm'))
    base=m.joint('robot_floating_base').qposadr[0]
    rotation=Rotation.from_quat(q[:,base+3:base+7],scalar_first=True)
    yaw_change=np.degrees((rotation*rotation[0].inv()).as_rotvec()[:,2])
    result=dict(scope='Recorded 50 Hz engineering motion diagnostics; human naturalness remains under review',
        human_review='pending',arms=arms,phases=rows,flags=flags,
        peak_base_translation_m=np.max(abs(q[:,base:base+3]-q[0,base:base+3]),axis=0).tolist(),
        peak_base_yaw_change_deg=float(np.max(abs(yaw_change))),
        trajectory_sha256=hashlib.sha256((out/'trajectory.h5').read_bytes()).hexdigest())
    (out/'motion_diagnostics.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(dict(flags=flags,arms=arms),indent=2));return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('study');parser.add_argument('name')
    a=parser.parse_args();audit(a.study,a.name)
