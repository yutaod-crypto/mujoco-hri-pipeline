"""Summarize recorded arm motion without equating G1 encoders to human anatomy."""
import argparse,json,hashlib
from pathlib import Path
import h5py,mujoco,numpy as np
from hri_benchmark.arm_posture import ARM_JOINTS,elbow_geometry

def audit(episode,output):
 p=Path(episode);m=mujoco.MjModel.from_xml_path(str(p/'scene.xml'));d=mujoco.MjData(m);result={};torso={}
 with h5py.File(p/'trajectory.h5') as f:
  time=np.r_[f['time'][:],f['terminal_time'][()]];qpos=np.vstack([f['qpos'][:],f['terminal_qpos'][:]])
  for side in ('left','right'):
   qa=[m.joint(side+'_'+n+'_joint').qposadr[0] for n in ARM_JOINTS];q=qpos[:,qa];speed=np.diff(q,axis=0)/np.diff(time)[:,None]
   joints={n:dict(min_deg=float(np.degrees(q[:,i].min())),max_deg=float(np.degrees(q[:,i].max())),travel_deg=float(np.degrees(abs(np.diff(q[:,i])).sum())),max_speed_rad_s=float(abs(speed[:,i]).max())) for i,n in enumerate(ARM_JOINTS)}
   bids=[m.body(side+'_'+n+'_link').id for n in ('shoulder_yaw','elbow','wrist_pitch')];bends=[]
   for row in qpos:d.qpos[:]=row;mujoco.mj_kinematics(m,d);bends.append(elbow_geometry(*d.xpos[bids])['bend_rad'])
   result[side]=dict(joints=joints,geometric_elbow_bend_deg=[float(np.degrees(min(bends))),float(np.degrees(max(bends)))],wrist_bend_over_45deg_fraction=float(np.mean(np.any(abs(q[:,5:7])>np.pi/4,axis=1))))
  for axis in ('yaw','pitch','roll'):
   q=qpos[:,m.joint('waist_'+axis+'_joint').qposadr[0]]
   torso[axis]=dict(min_deg=float(np.degrees(q.min())),max_deg=float(np.degrees(q.max())),travel_deg=float(np.degrees(abs(np.diff(q)).sum())),max_speed_rad_s=float(np.max(abs(np.diff(q)/np.diff(time)))))
 idle={}
 plan_path=p/'turn_plan.json';measure_path=p/'measurements.json'
 if plan_path.exists() and measure_path.exists():
  plan=json.loads(plan_path.read_text());phases=[r['phase']for r in json.loads(measure_path.read_text())];phases+=[phases[-1]]
  roles={'left':{'wait_clear','turn_to_cart','right_carry','right_lower_cart','right_release','right_clear','right_park_high','right_park','done','terminal'},'right':{'wait_clear','left_ready','left_lower','left_insert','left_close','done','terminal'}}
  if 'rest_arm'in plan:
   for side in ('left','right'):
    mask=np.array([phase in roles[side]for phase in phases]);qa=[m.joint(side+'_'+n+'_joint').qposadr[0]for n in ARM_JOINTS];q=qpos[:,qa]
    palms=[]
    for row in qpos[mask]:d.qpos[:]=row;mujoco.mj_kinematics(m,d);palms.append(d.xpos[m.body(side+'_hand_C_MC').id].copy())
    idle[side]=dict(samples=int(mask.sum()),phases=sorted(set(np.array(phases)[mask])),maximum_joint_deviation_from_declared_rest_rad=float(np.max(abs(q[mask]-plan['rest_arm'][side]),initial=0)),palm_world_bounds_m=[np.min(palms,axis=0).tolist(),np.max(palms,axis=0).tolist()] if palms else None)
 report=dict(torso=torso,idle=idle,base_motion_verified=False,scope='recorded engineering posture diagnostic, not human-motion acceptance',human_imitation_validated=False,forearm_axial_roll_separate=True,arms=result,artifact_sha256={n:hashlib.sha256((p/n).read_bytes()).hexdigest() for n in ('scene.xml','trajectory.h5')})
 Path(output).write_text(json.dumps(report,indent=2));print(json.dumps(dict(arms=result,torso=torso,idle=idle),indent=2))
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('episode');a.add_argument('output');v=a.parse_args();audit(v.episode,v.output)
