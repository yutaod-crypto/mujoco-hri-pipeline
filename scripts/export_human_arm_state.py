"""Export current anatomical arm state from recorded public bone transforms."""
import argparse,hashlib,json
from pathlib import Path
import h5py,mujoco,numpy as np
from scipy.spatial.transform import Rotation as R
from audit_human_motion import decode
from hri_benchmark.human import HumanRig
from hri_benchmark.human_arm import AnatomicalArm,COORDINATES,LOW_DEG,HIGH_DEG

def export(episode):
    out=Path(episode);audit=json.loads((out/'human_motion_checks.json').read_text())
    if audit.get('passed') is not True:raise ValueError('Human motion has not passed')
    for n,sha in audit['artifact_sha256'].items():
        if hashlib.sha256((out/n).read_bytes()).hexdigest()!=sha:raise ValueError('Motion evidence changed: '+n)
    spec=json.loads((out/'execution.json').read_text())['receiver']
    h=HumanRig(origin=spec['human_origin'],fingers=True,twist_bones=True,body_yaw=np.deg2rad(spec.get('body_yaw_degrees',0)))
    m=mujoco.MjModel.from_xml_path(str(out/'scene.xml'));ids={n:int(m.body('human_'+n).mocapid[0]) for n in h.names};arms={s:AnatomicalArm(h,s)for s in ('L','R')};qs={s:[]for s in arms};wrists={s:[]for s in arms}
    with h5py.File(out/'trajectory.h5')as f:
        times=np.r_[f['time'][:],float(f['terminal_time'][()])]
        for i,t in enumerate(times):
            last=i==len(times)-1
            quat=f['terminal_mocap_quat'][()] if last else f['mocap_quat'][i]
            pos=f['terminal_mocap_pos'][()] if last else f['mocap_pos'][i]
            rotations={n:R.from_quat(quat[j],scalar_first=True).as_matrix()for n,j in ids.items()}
            for side,arm in arms.items():qs[side].append(decode(arm,rotations)[0]);wrists[side].append(pos[ids['wrist.'+side]])
    arrays=dict(time_s=times)
    for side,label in [('L','left'),('R','right')]:
        q=np.asarray(qs[side]);arrays[label+'_q_rad']=q;arrays[label+'_velocity_rad_s']=np.vstack([np.zeros((1,7)),np.diff(q,axis=0)/np.diff(times)[:,None]]);arrays[label+'_wrist_position_world_m']=np.asarray(wrists[side])
    np.savez_compressed(out/'human_arm_state.npz',**arrays)
    meta=dict(schema_version=1,role='Observed current arm state; no private actor commands or future schedule',
              rows=len(times),coordinates=list(COORDINATES),lower_limits_deg=LOW_DEG.tolist(),upper_limits_deg=HIGH_DEG.tolist(),
              velocity='Backward finite difference using only current and previous recorded poses; reset velocity is zero',
              states='50 Hz pre-action states, followed by terminal state',source_artifact_sha256=audit['artifact_sha256'],
              npz_sha256=hashlib.sha256((out/'human_arm_state.npz').read_bytes()).hexdigest())
    (out/'human_arm_state.json').write_text(json.dumps(meta,indent=2)+'\n');print('Exported',len(times),'human arm states',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('episode');export(p.parse_args().episode)
