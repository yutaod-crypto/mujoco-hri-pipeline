"""Plan actual W01 finger clearance around the observed, rotated free fork."""
import numpy as np
import mujoco
from scipy.optimize import least_squares

def release_preshape(m,d,hand,clearance_margin=0.,thumb_reserve=0.):
 probe=mujoco.MjData(m);mujoco.mj_copyData(probe,m,d);q=d.qpos[hand.qa].copy();obj=m.body('fork').id;points=[]
 for finger in ('thumb','index'):
  hits=[]
  for i,c in enumerate(d.contact):
   ids=m.geom_bodyid[[c.geom1,c.geom2]]
   if obj not in ids:continue
   g=next((g for g in (c.geom1,c.geom2) if m.geom(g).name.startswith('right_'+finger)),None)
   if g is None:continue
   w=np.zeros(6);mujoco.mj_contactForce(m,d,i,w)
   if w[0]>.005:
    toward=c.frame[:3]*(1 if g==c.geom1 else -1);hits.append((w[0],g,c.pos.copy(),toward.copy()))
  if not hits:raise ValueError('Release planner requires both measured robot fingers')
  _,g,p,N=max(hits,key=lambda h:h[0]);local=d.geom_xmat[g].reshape(3,3).T@(p-d.geom_xpos[g]);points.append((g,local,p-.025*N))
 hg=[g for g in range(m.ngeom) if m.geom(g).name.startswith(('right_thumb','right_index')) and m.geom_contype[g]]
 og=[g for g in range(m.ngeom) if m.geom_bodyid[g]==obj and m.geom_contype[g]]
 other=[g for g in range(m.ngeom) if m.geom(g).name.startswith(('right_middle','right_ring','right_pinky','human_finger')) and m.geom_contype[g]]
 def residual(x):
  a=q.copy();a[:9]=x;probe.qpos[hand.qa]=hand.clip(a);mujoco.mj_forward(m,probe);res=[]
  for g,lp,target in points:res.extend(1000*(probe.geom_xpos[g]+probe.geom_xmat[g].reshape(3,3)@lp-target))
  for g in hg:
   for o in og:res.append(2500*min(0,mujoco.mj_geomDistance(m,probe,g,o,.03,None)-.003))
   for o in other:res.append(1000*min(0,mujoco.mj_geomDistance(m,probe,g,o,.01,None)-.001))
  res.extend(2*(x-q[:9]));return res
 lo=np.maximum(hand.low[:9],q[:9]-.8);hi=np.minimum(hand.high[:9],q[:9]+.8)
 sol=least_squares(residual,np.clip(q[:9],lo+1e-7,hi-1e-7),bounds=(lo,hi),max_nfev=180,diff_step=1e-4)
 result=q.copy();result[:9]=sol.x;result=hand.clip(result);residual(result[:9]);gap=min(mujoco.mj_geomDistance(m,probe,g,o,.01,None) for g in hg for o in og)
 info=dict(cost=float(sol.cost),minimum_robot_fork_clearance_m=float(gap),largest_joint_change_rad=float(max(abs(result-q))))
 if clearance_margin:
  from convex_clearance import ConvexForkClearance
  all_hand=[g for g in range(m.ngeom) if m.geom(g).name.startswith(('right_thumb','right_index','right_middle','right_ring','right_pinky','right_hand')) and m.geom_contype[g]]
  checker=ConvexForkClearance(m,all_hand,threshold=clearance_margin);candidates=[]
  # Unopposing the thumb clears its base as well as its fingertip. Test the
  # complete hand against all fork pieces, not only the two contact pads.
  for delta in [0.,-.05,-.10,-.15,-.20,-.25,-.30]:
   target=result.copy();target[0]+=delta;target=hand.clip(target);probe.qpos[hand.qa]=target;mujoco.mj_forward(m,probe)
   bound=min(checker.bound(probe,g,o) for g in all_hand for o in og)
   forbidden=any(c.dist<.0005 and any(g in all_hand for g in (c.geom1,c.geom2)) and any(m.geom(g).name.startswith(('human_','fixture_')) for g in (c.geom1,c.geom2)) for c in probe.contact)
   candidates.append(dict(thumb_change_rad=float(target[0]-result[0]),clearance_lower_bound_m=bound,forbidden_contact=bool(forbidden)))
   if bound>=clearance_margin and not forbidden:
    result=target;info.update(clearance_lower_bound_m=bound,clearance_margin_m=clearance_margin,clearance_candidates=candidates);break
  else:
   # A tine can also lie near an unused finger. Search small firmware-valid
   # adjustments of the complete hand instead of assuming thumb/index alone
   # determine the release clearance.
   base=result.copy();best=result.copy();best_gap=-1.;steps=[]
   def assess(target):
    probe.qpos[hand.qa]=target;mujoco.mj_forward(m,probe)
    bound=min(checker.bound(probe,g,o) for g in all_hand for o in og)
    bad=any(c.dist<.0005 and any(g in all_hand for g in (c.geom1,c.geom2)) and any(m.geom(g).name.startswith(('human_','fixture_')) for g in (c.geom1,c.geom2)) for c in probe.contact)
    return bound if not bad else -1.
   # Start from the best tested thumb opening, then refine other limiting links.
   for row in candidates:
    target=base.copy();target[0]+=row['thumb_change_rad'];target=hand.clip(target);bound=assess(target)
    if bound>best_gap:best=target;best_gap=bound
   for iteration in range(12):
    old_gap=best_gap;winner=None
    for joint in range(22):
     for delta in [-.05,.05]:
      target=best.copy();target[joint]+=delta;target=hand.clip(np.clip(target,base-.35,base+.35));bound=assess(target)
      if bound>best_gap+1e-6:best_gap=bound;winner=(target.copy(),joint,delta)
    if winner is None:break
    best,joint,delta=winner;steps.append(dict(joint=hand.names[joint],delta_rad=delta,clearance_lower_bound_m=best_gap))
    if best_gap>=clearance_margin:break
   if best_gap<clearance_margin:raise ValueError(f'No release opening with required complete-hand clearance; best {best_gap:.6f} m')
   result=best;info.update(clearance_lower_bound_m=best_gap,clearance_margin_m=clearance_margin,clearance_candidates=candidates,complete_hand_adjustments=steps)
 if thumb_reserve:
  if not 0<float(thumb_reserve)<=.25:raise ValueError('Thumb opening reserve must be at most 0.25 rad')
  from convex_clearance import ConvexForkClearance
  target=result.copy();target[0]-=float(thumb_reserve);target=hand.clip(target)
  all_hand=[g for g in range(m.ngeom) if m.geom(g).name.startswith(('right_thumb','right_index','right_middle','right_ring','right_pinky','right_hand')) and m.geom_contype[g]]
  checker=ConvexForkClearance(m,all_hand,threshold=max(.004,clearance_margin))
  probe.qpos[hand.qa]=target;mujoco.mj_forward(m,probe)
  bound=min(checker.bound(probe,g,o) for g in all_hand for o in og)
  bad=any(c.dist<.0005 and any(g in all_hand for g in (c.geom1,c.geom2)) and any(m.geom(g).name.startswith(('human_','fixture_')) for g in (c.geom1,c.geom2)) for c in probe.contact)
  if bound<max(.004,clearance_margin) or bad:raise ValueError('Additional thumb opening failed geometry clearance')
  info.update(thumb_opening_reserve_rad=float(result[0]-target[0]),reserve_clearance_lower_bound_m=float(bound));result=target
 info['largest_joint_change_rad']=float(max(abs(result-q)))
 return result,info

def retreat_path(env,hand_goal):
 """Screen short retreat directions against observed fork, human and fixtures."""
 m,d=env.model,env.data;arm=env.arm['right'];
 probe=mujoco.MjData(m);mujoco.mj_copyData(probe,m,d)
 p=d.xpos[arm['body']].copy();quat=d.xquat[arm['body']].copy();obj=m.body('fork').id
 hg=[g for g in range(m.ngeom) if m.geom(g).name.startswith(('right_thumb','right_index','right_middle','right_ring','right_pinky','right_hand')) and m.geom_contype[g]]
 og=[g for g in range(m.ngeom) if m.geom_bodyid[g]==obj and m.geom_contype[g]]
 from convex_clearance import ConvexForkClearance
 clearance=ConvexForkClearance(m,hg)
 # A palm-down grasp must also be allowed to withdraw upward. Derive the
 # direction from the measured palmar normal rather than assuming a side grasp.
 away=-d.xmat[arm['body']].reshape(3,3)[:,0];fork_axis=d.xmat[obj].reshape(3,3)[:,0]
 vectors=[[0,.17,0],[0,.17,.04],[0,.17,-.04],[.08,.15,0],[-.08,.15,0],[.04,.12,.08],[.17,0,0],[0,0,-.17],(.17*away).tolist(),(.15*away-.08*fork_axis).tolist(),(.12*away-.12*fork_axis).tolist(),[-.16,0,0],[-.16,0,-.035],[-.12,-.10,0],[-.12,-.10,-.035],[-.12,.10,0],[-.12,.10,-.035],[0,-.17,0],[0,-.17,-.035]];rows=[]
 for vector in vectors:
  gap=.2;bad=0;error=0.;jointpath=[]
  for u in np.linspace(0,1,25):
   probe.qpos[arm['qa']]=env.ik('right',p+np.array(vector)*u,quat);probe.qpos[env.hand['right'].qa]=hand_goal;mujoco.mj_forward(m,probe)
   error=max(error,env.last_ik['right']['position_error_m']);jointpath.append(probe.qpos[arm['qa']].tolist())
   gap=min(gap,min(clearance.bound(probe,g,o) for g in hg for o in og))
   for c in probe.contact:
    cats={env.geom_categories[c.geom1],env.geom_categories[c.geom2]}
    if 'robot' in cats and ('human' in cats or ('fixture' in cats and m.geom(c.geom1).name!='floor' and m.geom(c.geom2).name!='floor')) and c.dist<.0005:bad+=1
   if gap<=.004 or bad or error>=.006:break
  # Retime the Cartesian path using the sampled joint motion, with margin
  # below the actual 0.65 rad/s arm-command limit.
  phase=np.linspace(0,1,1001);blend=phase**3*(10-15*phase+6*phase*phase)
  qpath=np.array(jointpath);qtime=np.array([np.interp(blend,np.linspace(0,1,len(qpath)),qpath[:,j]) for j in range(7)]).T
  speed=float(np.max(np.abs(np.diff(qtime,axis=0)))*1000)
  duration=max(3.,speed/.35)
  rows.append(dict(vector=vector,duration_s=duration,joint_travel_rad=float(np.sum(np.max(abs(np.diff(qpath,axis=0)),axis=1))),minimum_hand_fork_clearance_m=float(gap),forbidden_pairs=bad,max_ik_error_m=float(error),arm_path=jointpath))
 valid=[r for r in rows if r['minimum_hand_fork_clearance_m']>.004 and r['forbidden_pairs']==0 and r['max_ik_error_m']<.006]
 valid.sort(key=lambda r:(r['duration_s'],r['joint_travel_rad']))
 if not valid:return None,dict(candidates=rows,failure='No screened retreat path')
 return np.array(valid[0]['vector']),dict(selected=valid[0],candidates=rows,distance_screen='Conservative convex-hull separating-axis lower bound; native dynamics and collision checks unchanged')
