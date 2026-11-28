"""Decode both diners' recorded arm motion; query mesh clearance explicitly."""
import argparse,hashlib,json
from pathlib import Path
import tempfile
import h5py,mujoco,numpy as np
from audit_human_motion import decode
from types import SimpleNamespace
from hri_benchmark.h103_shared_workspace import SharedDiningHumans
from hri_benchmark.convex_clearance import ConvexClearance


def audit(study, name):
 study_path=Path(study);out=study_path/name;states='trajectory.h5'
 from replay_example import relocate
 with tempfile.TemporaryDirectory(prefix='hri-human-audit-') as folder:
  scene=Path(folder)/'scene.xml';relocate(study_path/'scene.xml',scene)
  m=mujoco.MjModel.from_xml_path(str(scene))
 d=mujoco.MjData(m)
 e=SimpleNamespace(model=m,data=d,human=SharedDiningHumans(json.loads((study_path/'baseline_scene.json').read_text())))
 cc=ConvexClearance(m);expected=mujoco.MjData(m);clock_error=0.
 names=[m.body(int(b)).name for b in m.geom_bodyid];fixtures=np.array([g for g in range(m.ngeom)if m.geom_contype[g] and (m.geom(g).name or '').startswith('fixture_')],int);groups=[]
 for a in e.human.actors:
  arm={s:[g for g in range(m.ngeom)if m.geom_contype[g] and names[g].startswith(a.prefix) and names[g].endswith('.'+s) and names[g].removeprefix(a.prefix).startswith(('upperarm','lowerarm','wrist','finger'))]for s in ('L','R')}
  torso=[g for g in range(m.ngeom)if m.geom_contype[g] and names[g].startswith(a.prefix) and names[g].removeprefix(a.prefix).startswith(('spine','neck','head','upperleg','lowerleg'))]
  groups.append((a,arm,torso))
 worst={};ts=[];qs=[];ps=[];axis=bone=fk=0.;pairs=[]
 for a,arm,torso in groups:
  pairs.extend((g,h,'opposite_arm')for g in arm['L'] for h in arm['R'])
  pairs.extend((g,h,'arm_body')for g in arm['L']+arm['R']if 'upperarm' not in names[g] for h in torso)
  pairs.extend((g,int(h),'arm_fixture')for g in arm['L']+arm['R'] for h in fixtures)
 gs=np.array([p[0]for p in pairs]);hs=np.array([p[1]for p in pairs])
 with h5py.File(out/states)as f:
  indices=np.arange(0,len(f['time']),20);times=f['time'][indices]
  for i,t in enumerate(times):
   for k in ('qpos','mocap_pos','mocap_quat'):getattr(d,k)[:]=f[k][indices[i]]
   e.human.apply(m,expected,float(t))
   clock_error=max(clock_error,float(abs(d.mocap_pos-expected.mocap_pos).max()),float(abs(d.mocap_quat-expected.mocap_quat).max()))
   d.time=float(t);mujoco.mj_kinematics(m,d);qrow=[];prow=[]
   for a,arm,torso in groups:
    p={n:d.xpos[m.body(a.prefix+n).id]for n in a.names};r={n:d.xmat[m.body(a.prefix+n).id].reshape(3,3)for n in a.names};aq=[];ap=[]
    for s in ('L','R'):
     model=a.arms[s];q,errors=decode(model,r);aq.append(q);ap.append(p['wrist.'+s].copy());axis=max(axis,*errors.values())
     if np.all(q>=model.low-1e-7) and np.all(q<=model.high+1e-7):fk=max(fk,float(np.linalg.norm(model.forward(np.clip(q,model.low,model.high))[0]-p['wrist.'+s])))
     else:fk=float('inf')
     for first,last in [('upperarm01','lowerarm01'),('lowerarm01','wrist')]:bone=max(bone,abs(float(np.linalg.norm(p[last+'.'+s]-p[first+'.'+s])-np.linalg.norm(a.head[last+'.'+s]-a.head[first+'.'+s]))))
    qrow.append(aq);prow.append(ap)
   qs.append(qrow);ps.append(prow);ts.append(float(t))
   near=np.linalg.norm(d.geom_xpos[gs]-d.geom_xpos[hs],axis=1)<=m.geom_rbound[gs]+m.geom_rbound[hs]+.002
   for j in np.flatnonzero(near):
    g,h,kind=pairs[j];depth=max(0.,-cc.distance(d,g,h,.003))
    if depth>worst.get(kind,{}).get('penetration_m',0):worst[kind]=dict(time_s=float(t),penetration_m=depth,geoms=[m.geom(g).name,m.geom(h).name])
   if i%500==0:print('Human audit',round(float(t),2),flush=True)
 q=np.array(qs);p=np.array(ps);dt=np.diff(ts);v=np.diff(q,axis=0)/dt[:,None,None,None];acc=np.diff(v,axis=0)/dt[:-1,None,None,None];wv=np.linalg.norm(np.diff(p,axis=0)/dt[:,None,None,None],axis=-1)
 low=np.array([[a.arms[s].low for s in ('L','R')]for a in e.human.actors]);high=np.array([[a.arms[s].high for s in ('L','R')]for a in e.human.actors])
 checks=dict(shared_clock=clock_error<1e-12,complete_pose_clock=bool(np.allclose(dt,.02,atol=1e-9,rtol=0)),joint_limits=bool(np.all(q>=low-1e-7)and np.all(q<=high+1e-7)),allowed_axes=axis<1e-6,bone_continuity=bone<1e-6 and fk<1e-6,joint_speed=bool(abs(v).max()<=1.5),joint_acceleration=bool(abs(acc).max()<=12),wrist_speed=bool(wv.max()<=.65),nonadjacent_arm_body_clearance=worst.get('arm_body',{}).get('penetration_m',0)<=.003,opposite_arm_clearance=worst.get('opposite_arm',{}).get('penetration_m',0)<=.003,arm_fixture_clearance=worst.get('arm_fixture',{}).get('penetration_m',0)<=.001)
 report=dict(passed=all(checks.values()),checks=checks,pose_source='recorded physics execution',shared_clock_maximum_error=clock_error,scope='Both diners, both arms, 50 Hz recorded poses through the last complete sampling interval; independent anatomical decoding and explicit arm/body/fixture geometry queries. Static seated pelvis/thigh/cushion fit and dynamic human compliance are not certified.',maximum_axis_error_rad=axis,maximum_bone_error_m=bone,maximum_fk_error_m=fk,peak_joint_speed_rad_s=float(abs(v).max()),peak_joint_acceleration_rad_s2=float(abs(acc).max()),peak_wrist_speed_m_s=float(wv.max()),worst=worst,frames=len(ts),human_review='pending',artifact_sha256={str(f):hashlib.sha256(f.read_bytes()).hexdigest()for f in (study_path/'scene.xml',study_path/'baseline_scene.json',out/states)})
 (out/'dining_motion_report.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2),flush=True);return report

if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('study');p.add_argument('name');a=p.parse_args();raise SystemExit(0 if audit(a.study,a.name)['passed']else 1)
