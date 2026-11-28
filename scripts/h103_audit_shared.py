"""Independently decode recorded arm transforms and recompute access permissions."""
import argparse,hashlib,json
from pathlib import Path
import h5py,mujoco,numpy as np
from scipy.spatial.transform import Rotation
from audit_human_motion import decode
from hri_benchmark.h103_shared_workspace import SharedDiningEnv
from hri_benchmark.workspace_occupancy import ClearanceGate


def audit(out):
 out=Path(out);env=SharedDiningEnv(out/'scene.xml',json.loads((out/'shared_scene.json').read_text()));m,d=env.model,env.data
 rows=json.loads((out/'access.json').read_text());times=[];coordinates=[];positions=[];worst_axis=0.;worst_bone=0.;worst_fk=0.;mismatch=0
 cross_pairs=[];cross_depth=0.;cross_worst=None
 for a in env.human.actors:
  side_geoms={side:[g for g in range(m.ngeom) if m.geom_contype[g] and m.body(int(m.geom_bodyid[g])).name.startswith(a.prefix) and m.body(int(m.geom_bodyid[g])).name.endswith('.'+side) and any(part in m.body(int(m.geom_bodyid[g])).name for part in ('arm','wrist','finger'))] for side in ('L','R')}
  cross_pairs.extend((g,o) for g in side_geoms['L'] for o in side_geoms['R'])
 gates={n:ClearanceGate() for n in env.shared_spec['pickup_envelopes']};allow={n:[] for n in gates};blocked={n:[] for n in gates};left_block={n:False for n in gates}
 with h5py.File(out/'dining_states.h5') as f:
  if len(rows)!=len(f['time']):raise ValueError('Missing gate observations')
  for i,t in enumerate(f['time']):
   times.append(float(t));d.time=float(t)
   for k in ('qpos','qvel','ctrl','mocap_pos','mocap_quat'):getattr(d,k)[:]=f[k][i]
   mujoco.mj_forward(m,d);qrow=[];prow=[]
   for a in env.human.actors:
    p={n:d.xpos[m.body(a.prefix+n).id].copy() for n in a.names}
    r={n:d.xmat[m.body(a.prefix+n).id].reshape(3,3).copy() for n in a.names}
    actor_q=[];actor_p=[]
    for side,arm in a.arms.items():
     q,err=decode(arm,r);actor_q.append(q);actor_p.append(p['wrist.'+side]);worst_axis=max(worst_axis,*err.values())
     if np.all(q>=arm.low-1e-7) and np.all(q<=arm.high+1e-7):
      predicted,_=arm.forward(np.clip(q,arm.low,arm.high));worst_fk=max(worst_fk,float(np.linalg.norm(predicted-p['wrist.'+side])))
     else:worst_fk=float('inf')
     for first,last in [('upperarm01','lowerarm01'),('lowerarm01','wrist')]:
      expected=np.linalg.norm(a.head[last+'.'+side]-a.head[first+'.'+side]);actual=np.linalg.norm(p[last+'.'+side]-p[first+'.'+side]);worst_bone=max(worst_bone,float(abs(expected-actual)))
    qrow.append(actor_q);prow.append(actor_p)
   for g,o in cross_pairs:
    if np.linalg.norm(d.geom_xpos[g]-d.geom_xpos[o])>m.geom_rbound[g]+m.geom_rbound[o]+.003:continue
    depth=max(0.,-float(mujoco.mj_geomDistance(m,d,g,o,.004,None)))
    if depth>cross_depth:cross_depth=depth;cross_worst=dict(time_s=float(t),geoms=[m.geom(g).name,m.geom(o).name])
   coordinates.append(qrow);positions.append(prow)
   for n,g in gates.items():
    access=env.pickup_access(n);state=g.update(access,float(t));record=rows[i]['plates'][n]
    mismatch+=state['allowed']!=record['gate']['allowed'] or access['occupied']!=record['access']['occupied'] or abs(rows[i]['time_s']-t)>1e-9
    allow[n].append(state['allowed']);blocked[n].append(access['occupied'])
    left_block[n] |= any(b['body'].endswith('.L') for b in access['blockers'])
 times=np.asarray(times);q=np.asarray(coordinates);p=np.asarray(positions);v=np.diff(q,axis=0)/np.diff(times)[:,None,None,None];acc=np.diff(v,axis=0)/np.diff(times[:-1])[:,None,None,None]
 low=np.stack([[a.arms[s].low for s in ('L','R')] for a in env.human.actors]);high=np.stack([[a.arms[s].high for s in ('L','R')] for a in env.human.actors])
 def intervals(flags):
  result=[];start=None
  for i,flag in enumerate(flags+[False]):
   if flag and start is None:start=times[min(i,len(times)-1)]
   if not flag and start is not None:result.append([float(start),float(times[min(i,len(times)-1)])]);start=None
  return result
 gate_report={n:dict(blocked_intervals_s=intervals(blocked[n]),permitted_intervals_s=intervals(allow[n]),left_arm_was_blocker=left_block[n],permitted_while_occupied_count=sum(a and b for a,b in zip(allow[n],blocked[n]))) for n in gates}
 checks=dict(opposite_arm_clearance=cross_depth<=.003,complete_50hz_states=bool(len(times)==round(times[-1]/.02)+1 and np.allclose(np.diff(times),.02,atol=1e-9,rtol=0)),anatomical_limits=bool(np.all(q>=low-1e-7) and np.all(q<=high+1e-7)),allowed_axes=worst_axis<1e-6,connected_bones=worst_bone<1e-6 and worst_fk<1e-6,joint_speed=bool(abs(v).max()<=1.5),joint_acceleration=bool(abs(acc).max()<=12),wrist_speed=bool(np.linalg.norm(np.diff(p,axis=0)/np.diff(times)[:,None,None,None],axis=-1).max()<=.65),gate_matches_recorded_geometry=mismatch==0,never_permitted_while_occupied=all(x['permitted_while_occupied_count']==0 for x in gate_report.values()),both_plate_regions_have_left_arm_obstruction=all(left_block.values()),both_plate_regions_open_and_reblock=all(len(x['blocked_intervals_s'])>=2 and len(x['permitted_intervals_s'])>=1 for x in gate_report.values()))
 checks={k:bool(v) for k,v in checks.items()}
 report=dict(maximum_opposite_arm_penetration_m=cross_depth,worst_opposite_arm_pair=cross_worst,passed=all(checks.values()),checks=checks,scope='Recorded anatomy and pickup-access signal; no manipulation or full-path safety claim',gate=gate_report,max_axis_error_rad=worst_axis,max_bone_error_m=worst_bone,max_fk_error_m=worst_fk,peak_joint_speed_rad_s=float(abs(v).max()),peak_joint_acceleration_rad_s2=float(abs(acc).max()),left_wrist_travel_m=np.linalg.norm(np.diff(p[:,:,0],axis=0),axis=-1).sum(0).tolist(),human_review='pending',artifact_sha256={n:hashlib.sha256((out/n).read_bytes()).hexdigest() for n in ('scene.xml','shared_scene.json','dining_states.h5','access.json')})
 (out/'anatomy_access_report.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2));return report

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('out');a=p.parse_args();raise SystemExit(0 if audit(a.out)['passed'] else 1)
