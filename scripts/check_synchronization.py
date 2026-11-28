"""Audit timestamp alignment, phase ordering and recorded physical clearance."""
import argparse,gzip,json,html
from pathlib import Path
import numpy as np
import h5py,mujoco
from hri_benchmark.scene import ROOT

p=argparse.ArgumentParser();p.add_argument('episode');a=p.parse_args();out=Path(a.episode)
r=json.loads((out/'report.json').read_text());trace=json.loads((out/'control_trace.json').read_text());events=json.loads((out/'events.json').read_text())
m=mujoco.MjModel.from_xml_path(str(out/'scene.xml'));d=mujoco.MjData(m);meta=json.loads((out/'metadata.json').read_text())
with gzip.open(out/'oracle_observations.jsonl.gz','rt') as f:obs=[json.loads(l) for l in f]
with h5py.File(out/'trajectory.h5') as f:
 t=f['time'][:];q=f['qpos'][:];v=f['qvel'][:];mp=f['mocap_pos'][:];mq=f['mocap_quat'][:]
 checks=dict(states_actions_observations_align=len(t)==len(trace)==len(obs),
   timestamps_match=bool(np.allclose(t,[o['time'] for o in obs],atol=1e-10,rtol=0) and np.allclose(t,[c['start_time'] for c in trace],atol=1e-10,rtol=0)),
   actions_have_one_control_interval=all(abs(c['end_time']-c['start_time']-.02)<1e-9 for c in trace),
   actor_and_robot_oracle_poses_match=True,
   terminal_time_matches=abs(float(f['terminal_time'][()])-trace[-1]['end_time'])<1e-10)
 # Both agent-visible actor and robot poses are compared to the SAME saved state.
 for i in range(len(t)):
  d.qpos[:]=q[i];d.qvel[:]=v[i];d.mocap_pos[:]=mp[i];d.mocap_quat[:]=mq[i];d.time=t[i];mujoco.mj_forward(m,d)
  for name in ('human_wrist.L','human_wrist.R','right_hand_C_MC','left_hand_C_MC'):
   if not np.allclose(d.xpos[m.body(name).id],obs[i]['bodies'][name]['position'],atol=1e-10,rtol=0):checks['actor_and_robot_oracle_poses_match']=False
 robot=[g['id'] for g in meta['geoms'] if g['category']=='robot' and g['collision_enabled']]
 human=[g['id'] for g in meta['geoms'] if g['category']=='human' and g['collision_enabled']]
 rr=np.repeat(robot,len(human));hh=np.tile(human,len(robot));bounds=m.geom_rbound[rr]+m.geom_rbound[hh]
 clearances=[]
 for i in range(len(t)):
  d.qpos[:]=q[i];d.qvel[:]=v[i];d.mocap_pos[:]=mp[i];d.mocap_quat[:]=mq[i];mujoco.mj_forward(m,d)
  lower=np.linalg.norm(d.geom_xpos[rr]-d.geom_xpos[hh],axis=1)-bounds
  best=1.;pair=None
  for j in np.argsort(lower):
   if lower[j]>=best:break
   dist=mujoco.mj_geomDistance(m,d,int(rr[j]),int(hh[j]),best,None)
   if dist<best:best=float(dist);pair=[m.geom(int(rr[j])).name,m.geom(int(hh[j])).name]
  clearances.append(dict(time=float(t[i]),distance_m=best,geom_names=pair))
checks['minimum_sampled_robot_human_surface_distance_m']=min(c['distance_m'] for c in clearances)
checks['clearance_above_local_10cm_margin']=checks['minimum_sampled_robot_human_surface_distance_m']>=.10
checks['clearance_sampling_hz']=50
(out/'surface_clearance.json').write_text(json.dumps(clearances,indent=2))
checks['stage_order']=[e['stage'] for e in events if e['event']=='stage_complete']
checks['all_stages_complete_in_order']=checks['stage_order']==['settle','approach','pinch','release','withdraw']
active=False;checks['no_stage_completion_during_yield']=True
for e in events:
 if e['event']=='yield_begin':active=True
 if e['event']=='yield_end':active=False
 if active and e['event']=='stage_complete':checks['no_stage_completion_during_yield']=False
checks['yield_and_resume_exercised']=any(e['event']=='yield_begin' for e in events) and any(e['event']=='yield_end' for e in events)
from hri_benchmark.coordination import CoordinatedPolicy
from hri_benchmark.hand_control import W01Controller
planner=CoordinatedPolicy(obs[0],W01Controller(m,'right'))
checks['policy_recomputed_from_current_oracle']=all(planner(o)[0]==c['action'] for o,c in zip(obs,trace))
checks['no_private_schedule_in_oracle']=all(not(set(o)&{'human_clip_time','human_phase','human_config','execution','events','robot','future_actions'}) for o in obs)
checks['no_human_robot_contacts_at_1khz']=r['motion_metrics']['human_robot_contact_pairs']==0
checks['no_robot_fixture_contacts_except_floor_at_1khz']=r['motion_metrics']['robot_fixture_contact_pairs_excluding_floor']==0
checks['substep_count_correct']=r['motion_metrics']['audited_physics_steps']==len(t)*20
checks['source_snapshot_hashes_match']=True
import hashlib
for name,digest in r['source_sha256'].items():
 if hashlib.sha256((out/'source'/name).read_bytes()).hexdigest()!=digest:checks['source_snapshot_hashes_match']=False
frames=json.loads((out/'frames.json').read_text())
checks['preview_timestamps_match']=all(abs(t[e['state_index']]-e['time'])<1e-10 for e in frames)
checks['camera_timestamps_match']=all(abs(c['time']-t[int(frame.name.split('_')[-1])])<1e-10 for frame in (out/'agent_view').glob('frame_*') for c in json.loads((frame/'calibration.json').read_text()).values())
checks['fresh_replay']=json.loads((out/'replay.json').read_text()) if (out/'replay.json').exists() else None
checks['technical_checks_passed']=all(v for v in checks.values() if isinstance(v,bool)) and checks['fresh_replay'] is not None and checks['fresh_replay']['passed']
checks['human_review']='pending';checks['full_HRI_success']=False
(out/'synchronization_checks.json').write_text(json.dumps(checks,indent=2));print(json.dumps(checks,indent=2))
# A static shared-time-axis timeline. The trace is diagnostic, not a policy input.
width=1100;height=480;x0=150;scale=900/(t[-1]+.02)
s=['<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="480" viewBox="0 0 1100 480">', '<rect width="1100" height="480" fill="#101c23"/>','<g font-family="sans-serif" font-size="13" fill="#e8edf0">','<text x="20" y="26" font-size="19">Robot and human on one simulation clock</text>']
colors={'yield':'#bf754c','reach':'#488fa5','dwell':'#bf754c','withdraw':'#5c9c6e','rest':'#647582','done':'#647582','settle':'#728dba','approach':'#488fa5','pinch':'#b38e4b','release':'#8e7fa5','waiting':'#647582'}
for label,y,key in [('Robot command',75,'robot'),('Human motion',145,'human')]:
 s.append(f'<text x="12" y="{y+24}">{label}</text>');begin=0
 def phase(i):return trace[i]['robot']['command_phase'] if key=='robot' else trace[i]['human_phase']
 for i in range(1,len(trace)+1):
  if i==len(trace) or phase(i)!=phase(begin):
   name=phase(begin);end=trace[i-1]['end_time'];x=x0+trace[begin]['start_time']*scale;w=(end-trace[begin]['start_time'])*scale
   s.append(f'<rect x="{x:.2f}" y="{y}" width="{max(w,1):.2f}" height="38" fill="{colors.get(name,"#728dba")}"><title>{html.escape(name)}: {trace[begin]["start_time"]:.2f}–{end:.2f} s</title></rect>')
   if w>48:s.append(f'<text x="{x+4:.2f}" y="{y+23}" font-size="11">{html.escape(name)}</text>')
   begin=i
for sec in range(0,int(t[-1])+2,2):
 x=x0+sec*scale;s.append(f'<path d="M{x} 63V195" stroke="#d4e2e7" opacity=".15"/><text x="{x-6}" y="212">{sec}s</text>')
s.append('<text x="20" y="255">Measured palm speed (m/s), same time axis</text>')
speeds=[np.linalg.norm(o['bodies']['right_hand_C_MC']['linear_velocity_world']) for o in obs];top=max(.2,max(speeds)*1.1)
points=' '.join(f'{x0+t[i]*scale:.2f},{385-110*speeds[i]/top:.2f}' for i in range(len(t)))
s.append(f'<polyline points="{points}" fill="none" stroke="#81cad6" stroke-width="2"/>')
s.append(f'<text x="90" y="280">{top:.2f}</text><text x="110" y="385">0</text>')
s.append('<text x="20" y="435">Yield preserves the interrupted stage; measured settling gates every completion.</text><text x="20" y="458">Human motion is kinematic. This is a coordination diagnostic, not a package-transfer result.</text></g></svg>')
(out/'timeline.svg').write_text(''.join(s))
