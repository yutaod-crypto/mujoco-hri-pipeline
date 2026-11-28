import argparse,json,gzip
from pathlib import Path
import h5py,numpy as np,mujoco
from hri_benchmark.workcell_env import WorkcellEnv
from hri_benchmark.rendezvous import RendezvousPolicy
p=argparse.ArgumentParser();p.add_argument('episode');a=p.parse_args();out=Path(a.episode)
r=json.loads((out/'report.json').read_text());trace=json.loads((out/'control_trace.json').read_text());events=json.loads((out/'events.json').read_text());config=json.loads((out/'execution.json').read_text())
e=WorkcellEnv(out/'scene.xml',**{k:v for k,v in config.items() if k!='version'});m,d=e.model,e.data
with gzip.open(out/'oracle_observations.jsonl.gz','rt') as f:obs=[json.loads(line) for line in f]
planner=RendezvousPolicy(obs[0],e.hand['right'],motion=e.rendezvous_motion,standoff=e.rendezvous_standoff,object_name=e.transfer_object);matches=len(obs)==len(trace) and all(planner(o)[0]==row['action'] for o,row in zip(obs,trace))
with h5py.File(out/'trajectory.h5') as f:
 t=f['time'][:];poses=f['mocap_pos'][:];quats=f['mocap_quat'][:];held=t>=2.8
 drift=float(np.max(np.abs(poses[held]-poses[held][0])))
 qdrift=float(np.max(np.abs(quats[held]-quats[held][0])))
 robot=[g['id'] for g in e.schema['geoms'] if g['category']=='robot' and g['collision_enabled']]
 human=[g['id'] for g in e.schema['geoms'] if g['category']=='human' and g['collision_enabled']]
 rr=np.repeat(robot,len(human));hh=np.tile(human,len(robot));bound=m.geom_rbound[rr]+m.geom_rbound[hh];clearance=1.
 for i in range(len(t)):
  d.qpos[:]=f['qpos'][i];d.qvel[:]=f['qvel'][i];d.mocap_pos[:]=poses[i];d.mocap_quat[:]=quats[i];mujoco.mj_forward(m,d)
  lower=np.linalg.norm(d.geom_xpos[rr]-d.geom_xpos[hh],axis=1)-bound
  for j in np.argsort(lower):
   if lower[j]>=clearance:break
   clearance=min(clearance,mujoco.mj_geomDistance(m,d,int(rr[j]),int(hh[j]),clearance,None))
speed_limit=.10 if e.rendezvous_motion=='minimum_jerk' else .04
commands=np.array([row['action']['right']['position'] for row in trace]);cmd_speed=np.linalg.norm(np.diff(commands,axis=0),axis=1)/np.diff(t)
result=dict(spatial_rendezvous_completed=r['spatial_rendezvous_completed'],receiver_pose_hold_drift_m=drift,receiver_pose_hold_quaternion_drift=qdrift,
 human_stays_reaching=drift<1e-10 and qdrift<1e-10,robot_approaches_only_after_receiver_ready=all(row['robot']['receiver_ready'] for row in trace if row['robot']['command_phase']=='approach_receiving_area'),
 maximum_cartesian_command_speed_m_s=float(max(cmd_speed)),command_speed_limit_m_s=speed_limit,command_rate_within_limit=bool(max(cmd_speed)<=speed_limit+1e-9),
 minimum_sampled_robot_human_surface_distance_m=float(clearance),surface_distance_sampling_hz=50,
 robot_human_contacts_at_1khz=r['motion_metrics']['human_robot_contact_pairs'],robot_fixture_contacts_at_1khz=r['motion_metrics']['robot_fixture_contact_pairs_excluding_floor'],
 no_robot_human_contact=r['motion_metrics']['human_robot_contact_pairs']==0,no_robot_fixture_contact=r['motion_metrics']['robot_fixture_contact_pairs_excluding_floor']==0,
 no_adhesion_or_attachments=bool(m.neq==0 and not np.any(m.actuator_trntype==mujoco.mjtTrn.mjTRN_BODY)),
 policy_recomputed_from_current_oracle=matches,no_unearned_release=all(row['robot']['transfer_phase']=='approach' or row['robot']['transfer_phase']=='wait_receiver' for row in trace),
 physical_transfer_completed=False,human_review='pending')
result['fresh_replay']=json.loads((out/'replay.json').read_text()) if (out/'replay.json').exists() else None
result['fresh_replay_passed']=bool(result['fresh_replay'] and result['fresh_replay'].get('passed'))
result['coordination_checks_passed']=all(v for k,v in result.items() if isinstance(v,bool) and k!='physical_transfer_completed')
(out/'rendezvous_checks.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
