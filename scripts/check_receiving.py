"""Validate the negative receiving-start case without claiming pickup success."""
import argparse,json
from pathlib import Path
import h5py,numpy as np
p=argparse.ArgumentParser();p.add_argument('episode');a=p.parse_args();out=Path(a.episode)
r=json.loads((out/'report.json').read_text());trace=json.loads((out/'control_trace.json').read_text());events=json.loads((out/'grasp_events.json').read_text())
with h5py.File(out/'trajectory.h5') as f:
 poses=f['mocap_pos'][:];rot=f['mocap_quat'][:]
 result=dict(no_verified_grasp=not r['object_grasp_confirmed'] and not events,
    human_waits_every_sample=all(row['human_phase']=='waiting_for_object_grasp' and row['human_clip_time']==0 for row in trace),
    human_never_moves=bool(np.array_equal(poses,np.broadcast_to(poses[0],poses.shape)) and np.array_equal(rot,np.broadcast_to(rot[0],rot.shape))),
    empty_hand_closure_exercised=any(row['action']['right']['hand']=='pinch' for row in trace),
    robot_waits_for_receiver=any(row['robot']['command_phase']=='hold_for_receiver' for row in trace),
    no_timed_robot_release=not any(row['robot']['command_phase']=='release' for row in trace),
    terminal_actor_unchanged=bool(np.array_equal(f['terminal_mocap_pos'][:],poses[0]) and np.array_equal(f['terminal_mocap_quat'][:],rot[0])),
    no_robot_human_contacts=r['motion_metrics']['human_robot_contact_pairs']==0,
    no_robot_fixture_contacts=r['motion_metrics']['robot_fixture_contact_pairs_excluding_floor']==0)
result['negative_case_passed']=all(result.values());result['fresh_replay']=json.loads((out/'replay.json').read_text()) if (out/'replay.json').exists() else None
result['physical_pickup_success']=False;result['fork_present']=False;result['human_review']='pending'
(out/'receiving_checks.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
