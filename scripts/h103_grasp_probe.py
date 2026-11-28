"""H1-03 physical grasp component test; never a complete task success.

Approach, actuator-only close, unsupported lift/hold, lower and release.
"""
import argparse,json,time,hashlib
from pathlib import Path
import xml.etree.ElementTree as E
import h5py,mujoco,numpy as np
from scipy.spatial.transform import Rotation
from hri_benchmark.dining_scene import build_scene,smooth,OBJECTS
from hri_benchmark.dining_env import DiningEnv
from hri_benchmark.scene import ROOT,numbers

def run(kind='cup',pitch=180.,yaw=0.,thumb=1.05,render=False,out=None,grasp_file=None):
    out=Path(out) if out else ROOT/'demonstrations'/('h103_grasp_'+time.strftime('%Y%m%d_%H%M%S')+'_'+str(time.time_ns()%1000000))
    out.mkdir(parents=True);human=build_scene(out/'scene.xml')
    if kind=='plate':
        tree=E.parse(out/'scene.xml');tree.find("worldbody/body[@name='dish_returned_cup']").set('pos','.19 -.67 .761');tree.write(out/'scene.xml')
    env=DiningEnv(out/'scene.xml',human=human,ready_reset=False,profile='faster',interpolate_ik=True)
    m,d=env.model,env.data;arm=env.arm['right'];hand=env.hand['right'];name='returned_'+kind;obj=m.body('dish_'+name).id
    c=json.loads((ROOT/'configs/fork_anatomical_candidates.json').read_text())[0]
    initial=d.xpos[obj].copy()
    if kind=='cup':
        quat=(Rotation.from_euler('z',yaw,degrees=True)*Rotation.from_euler('y',pitch,degrees=True)).as_quat(scalar_first=True)
        center=initial+[0,0,.050];palm=center-Rotation.from_quat(quat,scalar_first=True).apply([.06,.01,.15])
        closed=hand.preset('power');closed[0]=thumb
        opened=hand.preset('pregrasp');opened[0]=.4
        for f in ('index','middle','ring','pinky'):
            ids=hand.finger_ids[f];opened[ids[-4]]= .30;opened[ids[-2]]=.65;opened[ids[-1]]=.30
    else:
        quat=np.asarray(c['palm_quaternion']);palm=np.asarray(c['palm_position'])+(initial+[-.09,0,.0275]-c['position'])
        opened=np.asarray(c['q']);closed=np.asarray(c['closed_q'])
    approach=np.array([0,0,.12]);fitted={}
    if grasp_file:
        fitted=json.loads(Path(grasp_file).read_text());palm=np.array(fitted['palm']);quat=np.array(fitted['quaternion_wxyz']);opened=np.array(fitted['open']);closed=np.array(fitted['closed']);approach=np.array(fitted.get('approach_offset',[0,0,.12]))
    d.qpos[arm['qa']]=fitted.get('arm_q',c['arm_q']);mujoco.mj_forward(m,d)
    d.qpos[arm['qa']]=env.ik('right',palm+approach,quat);d.qpos[hand.qa]=opened
    d.ctrl[:]=d.qpos[m.jnt_qposadr[m.actuator_trnid[:,0]]]
    for side,a in env.arm.items():
        env.arm_commands[side]=d.ctrl[a['aids']].copy();env.ik_reference_targets[side]=env.arm_commands[side].copy();env.arm_velocity[side][:]=0
    hand.command=d.qpos[hand.qa].copy();env.orientation['right']=quat;mujoco.mj_forward(m,d);env.previous=None
    reset_pen=min([float(ct.dist) for ct in d.contact]+[0.]);records=[];measurements=[];commands=[];fixture_hits=[];human_hits=[];error=None
    object_geoms={g for g in range(m.ngeom) if m.geom_bodyid[g]==obj}
    def sample():
        forces=hand.contacts(d,obj)[0];velocity=np.zeros(6);mujoco.mj_objectVelocity(m,d,mujoco.mjtObj.mjOBJ_BODY,obj,velocity,0)
        supported=False
        for ct in d.contact:
            names=[m.geom(g).name or '' for g in (ct.geom1,ct.geom2)]
            if any(g in object_geoms for g in (ct.geom1,ct.geom2)) and any(n.startswith('fixture_') or n=='floor' for n in names):supported=True
            if any(n.startswith('right_') for n in names) and any(n.startswith('fixture_') for n in names):fixture_hits.append(dict(time=float(d.time),geoms=names,penetration_m=float(-ct.dist)))
            if any(n.startswith(('right_','left_')) for n in names) and any(n.startswith('human_') for n in names):human_hits.append(dict(time=float(d.time),geoms=names))
        return dict(time=float(d.time),position=d.xpos[obj].tolist(),lift_m=float(d.xpos[obj,2]-initial[2]),tilt_deg=float(np.rad2deg(np.arccos(np.clip(d.xmat[obj].reshape(3,3)[2,2],-1,1)))),speed_m_s=float(np.linalg.norm(velocity[3:])),finger_force_n=forces,supported=supported,palm_error_m=float(env.last_ik.get('right',{}).get('position_error_m',0)))
    config=dict(task_id='H1-03',track='isolated_'+kind+'_grasp',pitch=pitch,yaw=yaw,thumb=thumb,kind=kind,initial_palm=(palm+approach).tolist(),palm=palm.tolist(),quaternion_wxyz=quat.tolist(),open=opened.tolist(),closed=closed.tolist(),initial_object_position=initial.tolist(),object_attachment=False,human_review='pending')
    config['grasp_parameters']=fitted
    config['measurement_frequency_hz']=50
    config['fresh_control_replay']='pending'
    (out/'execution.json').write_text(json.dumps(config,indent=2))
    (out/'source.py').write_bytes(Path(__file__).read_bytes())
    source_hashes={}
    for path in sorted((ROOT/'src/hri_benchmark').glob('*.py')):
        relative=path.relative_to(ROOT);target=out/'source'/relative;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(path.read_bytes());source_hashes[str(relative)]=hashlib.sha256(path.read_bytes()).hexdigest()
    source_hashes['scripts/h103_grasp_probe.py']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    (out/'source_sha256.json').write_text(json.dumps(source_hashes,indent=2))
    print('START',out,'reset_pen',reset_pen,'palm',palm.tolist(),flush=True)
    try:
        for step in range(750):
            t=float(d.time);lift=.12*smooth((t-5.)/1.7)*(1-smooth((t-10.)/1.7))
            pos=palm+approach*(1-smooth(t/2.2))+[0,0,lift]
            grip=smooth((t-2.2)/2.5)*(1-smooth((t-12)/2.))
            q=opened+(closed-opened)*grip
            if kind=='plate' and grip>.1:
                for finger,force_z in (('thumb',fitted.get('plate_preload_n',6.)),('index',-fitted.get('plate_preload_n',6.)+OBJECTS[name]['mass']*9.81)):
                    gid=m.geom('right_'+finger+'_elastomer').id;jp=np.zeros((3,m.nv));jr=np.zeros_like(jp)
                    mujoco.mj_jac(m,d,jp,jr,d.geom_xpos[gid],int(m.geom_bodyid[gid]));ids=hand.finger_ids[finger];dofs=m.jnt_dofadr[hand.jids[ids]]
                    q[ids]+=(jp[:,dofs].T@np.array([0,0,force_z])*grip)/m.actuator_gainprm[hand.aids[ids],0]
            if kind=='cup' and grip>.1 and fitted.get('radial_preload_n'):
                for finger in ('thumb','index','middle'):
                    gid=m.geom('right_'+finger+'_elastomer').id;jp=np.zeros((3,m.nv));jr=np.zeros_like(jp)
                    mujoco.mj_jac(m,d,jp,jr,d.geom_xpos[gid],int(m.geom_bodyid[gid]));ids=hand.finger_ids[finger];dofs=m.jnt_dofadr[hand.jids[ids]]
                    direction=d.xpos[obj]-d.geom_xpos[gid];direction[2]=0;direction/=max(np.linalg.norm(direction),1e-8)
                    q[ids]+=(jp[:,dofs].T@(direction*fitted['radial_preload_n'])*grip)/m.actuator_gainprm[hand.aids[ids],0]
            action={'right':dict(position=pos.tolist(),quaternion_wxyz=quat.tolist(),hand=q.tolist(),contact_guard=fitted.get('contact_guard',True))}
            records.append([t,d.qpos.copy(),d.qvel.copy(),d.ctrl.copy(),d.mocap_pos.copy(),d.mocap_quat.copy()]);commands.append(action);measurements.append(sample())
            env.step(action)
            if step%100==0:print(round(d.time,2),measurements[-1]['lift_m'],round(measurements[-1]['tilt_deg'],2),flush=True)
    except Exception as exc:error=repr(exc)
    measurements.append(sample())
    with h5py.File(out/'trajectory.h5','w') as f:
        for i,k in enumerate(('time','qpos','qvel','ctrl_before_command','mocap_pos','mocap_quat')):f[k]=np.array([r[i] for r in records])
        for k in ('qpos','qvel','ctrl','mocap_pos','mocap_quat'):f['terminal_'+k]=getattr(d,k)
        f['terminal_time']=d.time
    hold=[r for r in measurements if 8<=r['time']<10]
    checks=dict(valid_reset=reset_pen>=-.001,unsupported_retention=len(hold)>=99 and all(r['lift_m']>.09 and not r['supported'] and sum(v>.2 for v in r['finger_force_n'].values())>=2 and r['speed_m_s']<.035 for r in hold),upright_carry=bool(hold) and max(r['tilt_deg'] for r in hold)<20,robot_fixture_clearance=not fixture_hits,no_robot_human_contact=not human_hits,stable_release=measurements[-1]['supported'] and measurements[-1]['speed_m_s']<.02 and sum(measurements[-1]['finger_force_n'].values())<.1)
    report=dict(task_id='H1-03',track='grasp_component_only',checks=checks,component_passed=all(checks.values()) and error is None,full_task_success=False,exception=error,initial_penetration_m=reset_pen,fixture_hits=fixture_hits[:20],human_hits=human_hits[:20],human_review='pending',object_attachment=False,contact_measurement_hz=50,full_substep_audit=False,fresh_control_replay='pending')
    for filename,data in (('actions.json',commands),('measurements.json',measurements),('report.json',report)):(out/filename).write_text(json.dumps(data,indent=2))
    if render:
        from PIL import Image,ImageDraw
        r=mujoco.Renderer(m,width=640,height=480);opt=mujoco.MjvOption();opt.geomgroup[3:5]=0;opt.sitegroup[:]=0;frames=[]
        for row in records[::10]+[[d.time,d.qpos.copy(),d.qvel.copy(),d.ctrl.copy(),d.mocap_pos.copy(),d.mocap_quat.copy()]]:
            for i,k in enumerate(('qpos','qvel','ctrl','mocap_pos','mocap_quat'),1):getattr(d,k)[:]=row[i]
            d.time=row[0];mujoco.mj_forward(m,d);r.update_scene(d,camera='hand_closeup',scene_option=opt);im=Image.fromarray(r.render().copy());ImageDraw.Draw(im).text((8,8),f'H1-03 {kind} GRASP TEST | {d.time:.2f}s | NOT A FULL TASK',fill='white');frames.append(im)
        frames[0].save(out/'preview.webp',save_all=True,append_images=frames[1:],duration=200,loop=0);frames[0].save(out/'initial.png');frames[-1].save(out/'terminal.png');r.close()
    print('RESULT',out,json.dumps(report),flush=True)
    return out,report

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--kind',choices=['cup','plate'],default='cup');p.add_argument('--pitch',type=float,default=180);p.add_argument('--yaw',type=float,default=0);p.add_argument('--thumb',type=float,default=1.05);p.add_argument('--render',action='store_true');p.add_argument('--out');p.add_argument('--grasp-file');a=p.parse_args();run(**vars(a))
