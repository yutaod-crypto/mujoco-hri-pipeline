"""One bounded H1-03 free-arm design proposal; no simulator execution."""
import argparse,json,hashlib
from pathlib import Path
from copy import deepcopy
import mujoco,numpy as np
from scipy.spatial.transform import Rotation,Slerp
from hri_benchmark.arm_posture import ARM_JOINTS,elbow_geometry
from hri_benchmark.natural_reach import ReachIntent,design_reach
from hri_benchmark.motion_quality import path_shape


def build(source, output, selected=None):
    output.mkdir(parents=True,exist_ok=False)
    plan=json.loads((source/'turn_plan.json').read_text());result=deepcopy(plan)
    m=mujoco.MjModel.from_xml_path(str(source/'scene.xml'));d=mujoco.MjData(m)
    torso=m.body('torso_link').id;reports=[];intents=[]
    available=[('left_ready','left'),('left_park','left'),('left_carry','right')]
    selected=available if selected is None else selected
    if not selected or len(set(selected))!=len(selected) or any(x not in available for x in selected):raise ValueError('Unsupported or duplicate free-arm phase')
    for phase,side in selected:
        rows=[r for r in plan['path']if r['phase']==phase];new=[r for r in result['path']if r['phase']==phase]
        qa=[m.joint(side+'_'+j+'_joint').qposadr[0]for j in ARM_JOINTS]
        ids=[m.joint(side+'_'+j+'_joint').id for j in ARM_JOINTS]
        bids=[m.body(side+'_'+j+'_link').id for j in ('shoulder_yaw','elbow','wrist_pitch')]
        palm=m.body(side+'_hand_C_MC').id;base=[]
        for row in rows:
            for s in ('left','right'):
                for j,v in zip(ARM_JOINTS,row['arms'][s]):d.qpos[m.joint(s+'_'+j+'_joint').qposadr[0]]=v
            for a in ('yaw','pitch','roll'):d.qpos[m.joint('waist_'+a+'_joint').qposadr[0]]=row.get('waist_'+a+'_rad',0.)
            base.append(d.qpos.copy())
        def features(q,i):
            d.qpos[:]=base[i];d.qpos[qa]=q;mujoco.mj_kinematics(m,d)
            s,e,w=d.xpos[bids];offset=d.xmat[torso].reshape(3,3).T@(e-s)
            return dict(palm=d.xpos[palm].copy(),rotation=d.xmat[palm].reshape(3,3).copy(),
                elbow_offset=offset,bend_rad=elbow_geometry(s,e,w)['bend_rad'],
                elevation_rad=float(np.arccos(np.clip(-offset[2]/np.linalg.norm(offset),-1,1))))
        ref=np.array([r['arms'][side]for r in rows]);u=np.array([r['u']for r in rows])
        before=[features(q,i)for i,q in enumerate(ref)];start,end=before[0],before[-1]
        palm_route=(1-u[:,None])*start['palm']+u[:,None]*end['palm']
        # A continuous elbow plane is part of the requested motion, not left to IK.
        offsets=(1-u[:,None])*start['elbow_offset']+u[:,None]*end['elbow_offset']
        lengths=(1-u)*np.linalg.norm(start['elbow_offset'])+u*np.linalg.norm(end['elbow_offset'])
        offsets=offsets/np.linalg.norm(offsets,axis=1)[:,None]*lengths[:,None]
        rotations=Slerp([0,1],Rotation.from_matrix([start['rotation'],end['rotation']]))(u).as_matrix()
        intent=ReachIntent(palm_route,offsets,rotations,g1_elbow_index=3)
        lo=m.jnt_range[ids,0]+.012;hi=m.jnt_range[ids,1]-.012
        if side=='left':lo[1]=max(lo[1],.03)
        else:hi[1]=min(hi[1],-.03)
        lo[5:7]=np.maximum(lo[5:7],-np.radians(80));hi[5:7]=np.minimum(hi[5:7],np.radians(80))
        q,report=design_reach(ref,lo,hi,features,intent)
        for row,x in zip(new,q):row['arms'][side]=x.tolist()
        after=[features(x,i)for i,x in enumerate(q)]
        report.update(phase=phase,side=side,before_path=path_shape([f['palm']for f in before]),after_path=path_shape([f['palm']for f in after]))
        reports.append(report);print(json.dumps(report),flush=True)
        intents.append(dict(phase=phase,side=side,role='free_arm_transition',palm_route_m=palm_route.tolist(),elbow_route_torso_m=offsets.tolist(),palm_rotations=rotations.tolist(),preferred_wrist_deg=45,hard_wrist_deg=80,weights=intent.weights,torso_policy='preserve already planned torso; no base locomotion',endpoint_policy='preserve known grasp-compatible endpoint, flag comfort compromises'))
    if selected==available:
        clear=[r for r in result['path']if r['phase']=='right_clear'][-1]
        park=[r for r in result['path']if r['phase']=='right_park'];h0=np.array(clear['hands']['right']);h1=np.array(park[-1]['hands']['right'])
        for row in park:row['arms']['right']=deepcopy(clear['arms']['right']);row['hands']['right']=((1-row['u'])*h0+row['u']*h1).tolist()
        result['path']=[r for r in result['path']if r['phase']!='right_park_high'];result['phases']=[p for p in result['phases']if p['name']!='right_park_high']
        for phase in result['phases']:
            if phase['name']=='right_park':phase['duration']=1.4
        result['terminal_arm']=deepcopy(clear['arms']);result['motion_quality_gate']=dict(version=1,required=True)
    result['motion_quality_gate']=dict(version=1,required=True)
    result['motion_design']=dict(version=1,required=True,phase_sides=[[r['phase'],r['side']]for r in reports],method='hand and elbow routes with coordinated joint optimization',physical_admission=False)
    (output/'candidate_turn_plan.json').write_text(json.dumps(result,indent=2))
    (output/'motion_intents.json').write_text(json.dumps(intents,indent=2))
    (output/'design_report.json').write_text(json.dumps(dict(candidate_eligible=all(r['candidate_eligible']for r in reports),phases=reports,physical_admission=False,artifact_sha256={'turn_plan.json':hashlib.sha256((output/'candidate_turn_plan.json').read_bytes()).hexdigest(),'scene.xml':hashlib.sha256((source/'scene.xml').read_bytes()).hexdigest(),'motion_intents.json':hashlib.sha256((output/'motion_intents.json').read_bytes()).hexdigest()},source_sha256={n:hashlib.sha256((source/n).read_bytes()).hexdigest()for n in ('scene.xml','turn_plan.json')}),indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('output',type=Path);p.add_argument('--phase',action='append',help='Named free-arm phase:side; default all supported phases');args=p.parse_args();build(args.source.resolve(),args.output.resolve(),None if args.phase is None else [tuple(x.split(':'))for x in args.phase])
