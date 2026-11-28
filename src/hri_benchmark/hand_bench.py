"""Physical W01 close/lift/hold/release test on an actuated linear wrist stage.
This is an isolated hand test, not a successful G1 task. No object attachment.
"""
import argparse,json,time,hashlib
from pathlib import Path
import xml.etree.ElementTree as E
import numpy as np
import mujoco
from .scene import ROOT,sub,numbers
from .hand_control import W01Controller

def build(path,center=(.045,.01,.14),radius=.03,mass=.06,shape="box"):
    folder=ROOT/'assets/vendor/sharpa/wave_01/right_sharpa_wave'
    root=E.parse(folder/'right_sharpa_wave.xml').getroot();root.find('compiler').set('meshdir',str(folder/'meshes'))
    sub(root,'option',timestep='.001',integrator='implicitfast',cone='elliptic',iterations='100')
    sub(root,'visual');sub(root.find('visual'),'global',offwidth='960',offheight='720')
    world=root.find('worldbody');palm=world.find('body');palm.set('pos','0 0 .92');palm.set('quat','.707106781 0 .707106781 0')
    for b in palm.iter('body'):b.set('gravcomp','1')
    sub(palm,'joint',name='stage_z',type='slide',axis='-1 0 0',range='0 .25',damping='5',armature='.5')
    sub(root.find('actuator'),'position',name='stage_z_ctrl',joint='stage_z',kp='1500',kv='100',ctrlrange='0 .25',forcerange='-60 60')
    for a in root.findall('actuator/position'):
        if 'right_' in a.get('name',''):
            cap=.6 if any(s in a.get('name') for s in ['PIP','DIP','_IP_','pinky_CMC']) else 2.
            a.set('forcerange',f'-{cap} {cap}')
    sub(world,'geom',name='floor',type='plane',size='2 2 .1',rgba='.17 .20 .23 1')
    center=np.array([[0,0,1],[0,1,0],[-1,0,0]])@np.array(center)+[0,0,.92]
    top=center[2]-radius
    sub(world,'geom',name='pedestal',type='box',pos=numbers([center[0],center[1],top/2]),size=numbers([.25,.25,top/2]),friction='1 .005 .0001',rgba='.4 .45 .5 1')
    obj=sub(world,'body',name='test_object',pos=numbers(center));sub(obj,'freejoint',name='object_free')
    sub(obj,'geom',name='test_object_geom',type=shape,size=numbers([radius]*3) if shape=='box' else radius,mass=mass,friction='1 .01 .001',condim='4',rgba='.9 .42 .08 1')
    sub(world,'light',pos='.5 -.4 1.7',dir='-.3 .2 -1',diffuse='.9 .9 .9')
    sub(world,'light',pos='-.3 .4 1.4',dir='.2 -.2 -1',diffuse='.5 .5 .5')
    pos=np.array([.60,-.45,1.15]);target=np.array([.13,0,.95]);z=(pos-target)/np.linalg.norm(pos-target);x=np.cross([0,0,1],z);x/=np.linalg.norm(x);y=np.cross(z,x)
    sub(world,'camera',name='hand',pos=numbers(pos),xyaxes=numbers(np.r_[x,y]),fovy='36')
    E.indent(root);E.ElementTree(root).write(path,encoding='unicode');return center

def run(out=None, center=(.045,.01,.14), radius=.03, mass=.06, preset='power', render=True, negative=False,shape='box',preshape=False):
    out=Path(out) if out else ROOT/'demonstrations'/('hand_'+time.strftime('%Y%m%d_%H%M%S')+'_'+str(time.time_ns()%1000000));out.mkdir(parents=True,exist_ok=False)
    source=out/'source';source.mkdir()
    for filename in ['hand_bench.py','hand_control.py','scene.py']:(source/filename).write_bytes((ROOT/'src/hri_benchmark'/filename).read_bytes())
    initial=build(out/'scene.xml',center,radius,mass,shape);m=mujoco.MjModel.from_xml_path(str(out/'scene.xml'));d=mujoco.MjData(m);hand=W01Controller(m,vmax=.8,amax=2.5)
    obj=m.body('test_object').id;stage=m.actuator('stage_z_ctrl').id;records=[];frames=[];error=None
    initial_hand=hand.preset('open')
    if preshape:
        initial_hand=hand.preset(preset);initial_hand[0]-=.2;initial_hand[8]-=.25;initial_hand[12]-=.25;initial_hand=hand.clip(initial_hand)
        d.qpos[hand.qa]=initial_hand;d.ctrl[hand.aids]=initial_hand
    mujoco.mj_forward(m,d)
    initial_penetration=min([float(c.dist) for c in d.contact if m.geom_bodyid[c.geom1]==obj or m.geom_bodyid[c.geom2]==obj]+[0.])
    renderer=mujoco.Renderer(m,height=480,width=640) if render else None
    option=mujoco.MjvOption();option.geomgroup[3]=0
    try:
        for step in range(1700):
            t=d.time
            def smooth(v):v=np.clip(v,0,1);return v**3*(10-15*v+6*v*v)
            if t<1:phase='settle'
            elif t<6:phase='close'
            elif t<8:phase='lift'
            elif t<11:phase='hold'
            elif t<13:phase='lower'
            else:phase='release'
            target=hand.preset('open') if negative else (initial_hand+(hand.preset(preset)-initial_hand)*smooth((t-1)/5))*(1-smooth((t-13)/3))
            d.ctrl[stage]=.18*smooth((t-6)/2)*(1-smooth((t-11)/2))
            forces=hand.update(d,target,.01,contact_guard=True,object_body=obj,force_limit=1.5)
            records.append((t,d.qpos.copy(),d.qvel.copy(),d.ctrl.copy(),d.xpos[obj].copy(),np.array(list(forces.values())),phase))
            for _ in range(10):
                before=d.time;mujoco.mj_step(m,d)
                if d.time<=before or any(d.warning[w].number for w in (mujoco.mjtWarning.mjWARN_BADQACC,mujoco.mjtWarning.mjWARN_BADQVEL,mujoco.mjtWarning.mjWARN_BADQPOS)):raise FloatingPointError('MuJoCo instability')
            mujoco.mj_forward(m,d)
            if renderer and step%10==0:
                renderer.update_scene(d,camera='hand',scene_option=option);frames.append(renderer.render().copy())
    except Exception as e:error=repr(e)
    finally:
        if renderer:renderer.close()
    import h5py
    with h5py.File(out/'trajectory.h5','w') as h:
        for i,key in enumerate(['time','qpos','qvel','ctrl','object_position','finger_normal_force_N','phase']):
            h.create_dataset(key,data=np.array([r[i] for r in records],dtype='S16' if key=='phase' else None))
        h.create_dataset('terminal_qpos',data=d.qpos);h.create_dataset('terminal_qvel',data=d.qvel)
        h.attrs['state_alignment']='pre-action state and command for following 10 ms';h.attrs['actuator_names']=json.dumps([m.actuator(i).name for i in range(m.nu)])
    hold=[r for r in records if 8.5<r[0]<10.5];heights=np.array([r[4][2] for r in hold]);forces=np.array([r[5] for r in hold])
    report=dict(track='isolated_physical_W01_actuated_wrist_stage',human_review='pending',object_center_local=list(center),radius=radius,mass=mass,preset=preset,negative_control=negative,preshape_at_reset=preshape,initial_max_object_penetration_m=-initial_penetration,reset_valid=bool(initial_penetration>=-.001),object_shape=shape,box_half_extents_m=[radius]*3 if shape=='box' else None,lift_axis_world=[0,0,1],model_sha256=hashlib.sha256((out/'scene.xml').read_bytes()).hexdigest(),source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in source.glob('*.py')},object_attachment=False,exception=error,minimum_hold_lift_m=float(heights.min()-initial[2]) if len(heights) else None,hold_contact_fraction=float(np.mean(np.sum(forces>0.05,axis=1)>=2)) if len(hold) else 0,release_height_m=float(d.xpos[obj,2]),full_HRI_success=False)
    report['physical_lift_hold']=bool(initial_penetration>=-.001 and error is None and len(hold)>100 and report['minimum_hold_lift_m']>.12 and report['hold_contact_fraction']>.95)
    (out/'report.json').write_text(json.dumps(report,indent=2))
    if frames:
        from PIL import Image
        images=[Image.fromarray(f) for f in frames];images[0].save(out/'preview.gif',save_all=True,append_images=images[1:],duration=100,loop=0);images[0].save(out/'initial.png');images[95].save(out/'hold.png')
    print(json.dumps(dict(path=str(out),**report),indent=2));return out,report

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out');p.add_argument('--center',type=float,nargs=3,default=[.045,.01,.14]);p.add_argument('--radius',type=float,default=.03);p.add_argument('--mass',type=float,default=.06);p.add_argument('--preset',default='power');p.add_argument('--no-render',action='store_true');p.add_argument('--negative',action='store_true');p.add_argument('--preshape',action='store_true');p.add_argument('--shape',choices=['box','sphere'],default='box');a=p.parse_args();run(a.out,a.center,a.radius,a.mass,a.preset,not a.no_render,a.negative,a.shape,a.preshape)
