"""Locate measured quiet intervals throughout an episode; quiet is not failure."""
import argparse,hashlib,json
from pathlib import Path
import h5py,mujoco,numpy as np


def audit(episode):
    ep=Path(episode);model=mujoco.MjModel.from_xml_path(str(ep/'scene.xml'))
    rows=json.loads((ep/'measurements.json').read_text())
    arm=[int(model.joint('right_'+n+'_joint').dofadr[0]) for n in ('shoulder_pitch','shoulder_roll','shoulder_yaw','elbow','wrist_roll','wrist_pitch','wrist_yaw')]
    hand=[int(model.jnt_dofadr[j]) for j in range(model.njnt) if (model.joint(j).name or '').startswith(tuple('right_'+f+'_' for f in ('thumb','index','middle','ring','pinky')))]
    human=[int(model.body_mocapid[b]) for b in range(model.nbody) if (model.body(b).name or '').startswith('human_') and model.body_mocapid[b]>=0]
    with h5py.File(ep/'trajectory.h5') as f:
        t=f['time'][:];end=float(f['terminal_time'][()]);v=f['qvel'][:]
        quiet=(np.max(abs(v[:,arm]),axis=1)<.04)&(np.max(abs(v[:,hand]),axis=1)<.06)
        p=f['mocap_pos'][:,human];q=f['mocap_quat'][:,human]
    if len(t)!=len(rows) or not np.allclose(t,[r['time'] for r in rows]):raise ValueError('Measurement/trajectory clocks differ')
    dt=np.diff(t);speed=np.max(np.linalg.norm(np.diff(p,axis=0),axis=2)/dt[:,None],axis=1)
    angular=np.max(2*np.arccos(np.clip(np.abs(np.sum(q[1:]*q[:-1],axis=2)),0,1))/dt[:,None],axis=1)
    human_moves=np.r_[False,(speed>.01)|(angular>.08)]
    intervals=[];start=None
    for i in range(len(t)+1):
        if i<len(t) and quiet[i]:
            if start is None:start=i
        elif start is not None:
            until=float(t[i]) if i<len(t) else end
            if until-t[start]>=.25:
                phases=list(dict.fromkeys(r['phase'] for r in rows[start:i]))
                intervals.append(dict(start_s=float(t[start]),end_s=until,duration_s=until-float(t[start]),phases=phases,human_moving_fraction=float(np.mean(human_moves[start:i]))))
            start=None
    result=dict(schema_version=1,episode=ep.name,duration_s=end,thresholds=dict(robot_arm_joint_rad_s=.04,robot_finger_joint_rad_s=.06,minimum_interval_s=.25,human_bone_translation_m_s=.01,human_bone_rotation_rad_s=.08),quiet_intervals=intervals,scope='Measured low-motion intervals, including smooth acceleration/deceleration tails. A stationary robot may be waiting for human movement or measured support; this audit alone does not authorize deleting a hold.',artifact_sha256={n:hashlib.sha256((ep/n).read_bytes()).hexdigest() for n in ['trajectory.h5','measurements.json','scene.xml','events.json']})
    (ep/'pause_audit.json').write_text(json.dumps(result,indent=2)+'\n');return result

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('episode');a=parser.parse_args()
    result=audit(a.episode);print(json.dumps({k:v for k,v in result.items() if k!='artifact_sha256'},indent=2))
