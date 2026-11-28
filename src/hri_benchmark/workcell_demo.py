"""Synchronized HRI control diagnostic, privileged observations and action replay."""
import argparse,gzip,hashlib,json,time
from pathlib import Path
import numpy as np
import mujoco
import h5py
from .scene import ROOT
from .workcell import build_workcell
from .workcell_env import WorkcellEnv
from .observations import cameras
from .coordination import CoordinatedPolicy
from .rendezvous import RendezvousPolicy


def record(seconds=22,profile='smooth',human_delay=0.,human_pause=0.,render=True,receive_object=None,human_mode='independent',task_definition=None,human_profile='adult_170_medium',human_action='reach_hold',rendezvous_motion='minimum_jerk',camera_hz=5,interpolate_ik=False,object_kind='fork'):
    out=ROOT/'demonstrations'/('workcell_'+time.strftime('%Y%m%d_%H%M%S')+'_'+str(time.time_ns()%1000000));out.mkdir(parents=True)
    if task_definition is not None:
        (out/'task_definition.json').write_text(json.dumps(task_definition,indent=2))
    from .human_profiles import specification
    human_spec=specification(human_profile,human_action)
    if camera_hz<=0 or abs(50/camera_hz-round(50/camera_hz))>1e-9:raise ValueError('Camera rate must divide 50 Hz')
    config=dict(version=9,transfer_object='fork' if object_kind=='fork' else 'package_0',interpolate_ik=interpolate_ik,human_spec=human_spec,rendezvous_motion=rendezvous_motion,rendezvous_standoff=.40,human_mode=human_mode,park_left=human_mode=='held_receive',ready_reset=True,profile=profile,receive_object=receive_object,human_config=dict(start_delay=human_delay,dwell_extension=human_pause),control_dt=.02)
    (out/'execution.json').write_text(json.dumps(config,indent=2))
    xml,human,cfg=build_workcell(out/'scene.xml',human_spec=human_spec,object_kind=object_kind);env=WorkcellEnv(xml,human,audit=True,**{k:v for k,v in config.items() if k!='version'});m,d=env.model,env.data
    (out/'scene_config.json').write_text(json.dumps(cfg,indent=2))
    (out/'metadata.json').write_text(json.dumps(env.schema,indent=2))
    source=out/'source';source.mkdir();hashes={}
    for p in (ROOT/'src/hri_benchmark').glob('*.py'):
        data=p.read_bytes();(source/p.name).write_bytes(data);hashes[p.name]=hashlib.sha256(data).hexdigest()
    obs=env.observe();planner=RendezvousPolicy(obs,env.hand['right'],motion=rendezvous_motion,standoff=env.rendezvous_standoff,object_name=env.transfer_object) if human_mode=='held_receive' else CoordinatedPolicy(obs,env.hand['right'],receiving=receive_object is not None);initial_qpos=d.qpos.copy();initial_qvel=d.qvel.copy()
    camera_frames=[]
    rows=[];actions=[];frames=[];frame_map=[];trace=[];exception=None;audit=[]
    option=mujoco.MjvOption();option.geomgroup[3:5]=0;option.sitegroup[4]=0
    r=mujoco.Renderer(m,width=960,height=720) if render else None
    observations=gzip.open(out/'oracle_observations.jsonl.gz','wt');substeps=gzip.open(out/'physics_audit.jsonl.gz','wt');sf=out/'agent_view'
    try:
        for k in range(round(seconds/env.control_dt)):
            action,status=planner(obs);actions.append(action)
            clip,human_phase=env.clock.sample(d.time)
            entry=dict(index=k,start_time=float(d.time),planned_end_time=float(d.time+env.control_dt),human_clip_time=clip,human_phase=human_phase,robot=status,action=action)
            trace.append(entry)
            rows.append((d.time,d.qpos.copy(),d.qvel.copy(),d.ctrl.copy(),d.actuator_force.copy(),d.mocap_pos.copy(),d.mocap_quat.copy()))
            observations.write(json.dumps(obs,separators=(',',':'))+'\n')
            if render and (k%round(50/camera_hz)==0):
                r.close();r=None
                camera_records=cameras(m,d,sf/f'frame_{k:04d}',width=640 if object_kind=='fork' else 320,height=480 if object_kind=='fork' else 240,names=('robot_head','left_wrist','right_wrist'),pointcloud=k in [0,150,300])
                camera_frames.append(dict(state_index=k,time=float(d.time),path=f'agent_view/frame_{k:04d}',camera_names=list(camera_records)))
                (sf/f'frame_{k:04d}'/'oracle.json').write_text(json.dumps(obs,indent=2))
                r=mujoco.Renderer(m,width=960,height=720)
            if render and k%5==0:
                r.update_scene(d,camera='front',scene_option=option);frames.append(r.render().copy())
                frame_map.append(dict(frame=len(frames)-1,state_index=k,time=float(d.time),robot=status['command_phase'],human=human_phase))
            obs=env.step(action);entry['end_time']=float(d.time)
            for row in env.audit_rows:
                substeps.write(json.dumps(row,separators=(',',':'))+'\n')
                audit.append({key:value for key,value in row.items() if key not in ('ctrl','human_contacts','fixture_contacts')})
    except Exception as e:
        import traceback
        exception=repr(e);(out/'traceback.txt').write_text(traceback.format_exc());print(traceback.format_exc())
    finally:
        observations.close();substeps.close()
        if r is not None:r.close()
    with h5py.File(out/'trajectory.h5','w') as f:
        for i,name in enumerate(['time','qpos','qvel','ctrl_before_command','actuator_force','mocap_pos','mocap_quat']):f.create_dataset(name,data=np.array([row[i] for row in rows]),compression='gzip')
        for name,value in dict(initial_qpos=initial_qpos,initial_qvel=initial_qvel,terminal_qpos=d.qpos,terminal_qvel=d.qvel,terminal_mocap_pos=d.mocap_pos,terminal_mocap_quat=d.mocap_quat,terminal_time=d.time).items():f.create_dataset(name,data=value)
        f.attrs['alignment']='row i = both actors at actions[i] start time; physics_audit logs applied controls and interval timestamps';f.attrs['control_dt']=env.control_dt
    (out/'camera_frames.json').write_text(json.dumps(dict(camera_hz=camera_hz,frames=camera_frames),indent=2))
    (out/'human_contact_summary.json').write_text(json.dumps(env.contact_meter.summary(),indent=2))
    (out/'human_model.json').write_text(json.dumps(dict(profile=human_profile,specification=human_spec,source='https://github.com/makehumancommunity/makehuman',collision='per-bone convex hulls of source mesh vertices',bones=len(human.names),pieces=human.collision_pieces,kinematic=True),indent=2))
    (out/'actions.json').write_text(json.dumps(actions));(out/'control_trace.json').write_text(json.dumps(trace,indent=2))
    (out/'events.json').write_text(json.dumps(planner.events,indent=2));(out/'frames.json').write_text(json.dumps(frame_map,indent=2))
    (out/'terminal_oracle.json').write_text(json.dumps(env.observe(),indent=2))
    from PIL import Image,ImageDraw
    images=[]
    for frame,entry in zip(frames,frame_map):
        im=Image.fromarray(frame);draw=ImageDraw.Draw(im);draw.rectangle((0,0,960,42),fill=(17,30,36))
        draw.text((12,7),f"SIM t={entry['time']:.2f}s | ROBOT: {entry['robot']} | HUMAN: {entry['human']}",fill='white')
        draw.text((12,24),('Human holds receiving pose / spatial rendezvous only / object transfer unverified' if human_mode=='held_receive' else 'RECEIVING BLOCKED until object grasp / empty-hand closure is not a pickup' if receive_object and not env.grasp_monitor.gate.confirmed_at else 'Coordination diagnostic / no package transfer / visual review pending'),fill='white');images.append(im)
    if images:
        durations=[round(1000*(frame_map[i+1]['time']-entry['time'])) if i+1<len(frame_map) else round(5000*env.control_dt) for i,entry in enumerate(frame_map)]
        images[0].save(out/'preview.gif',save_all=True,append_images=images[1:],duration=durations,loop=0)
        for i in sorted(set([0,min(30,len(images)-1),len(images)-1])):images[i].save(out/f'frame_{i:04d}.png')
    metrics={}
    if audit:
        for key in ('arm_speed_max','hand_speed_max','arm_acceleration_max','hand_acceleration_max','arm_jerk_max','palm_speed_max','command_velocity_max','command_acceleration_max'):metrics[key]=max(row[key] for row in audit)
        metrics['arm_acceleration_rms']=float(np.sqrt(np.mean([row['arm_acceleration_squared_mean'] for row in audit])))
        metrics['palm_wrist_center_distance_min_m']=min(row['palm_wrist_center_distance_m'] for row in audit)
        for key in ('human_robot_contact_pairs','robot_fixture_contact_pairs_excluding_floor'):metrics[key]=sum(row[key] for row in audit)
        metrics['audited_physics_steps']=len(audit)
    grasp_confirmed=env.grasp_monitor is not None and env.grasp_monitor.gate.confirmed_at is not None
    if env.grasp_monitor is not None:(out/'grasp_events.json').write_text(json.dumps(env.grasp_monitor.gate.events,indent=2))
    report=dict(track='held_receiving_rendezvous' if human_mode=='held_receive' else ('receiving_start_gate_diagnostic' if receive_object else 'workcell_control_and_oracle_demo'),version=9,human_review='pending',exception=exception,steps=len(rows),duration=float(d.time),
                execution=config,motion_metrics=metrics,spatial_rendezvous_completed=bool(human_mode=='held_receive' and planner.completed_at is not None),receive_object=receive_object,object_grasp_confirmed=grasp_confirmed,receiving_reach_started=any(e['human_phase'] in ('reach','reach_to_receive') for e in trace),receiving_status=('grasp_confirmed' if grasp_confirmed else 'blocked_no_confirmed_grasp') if receive_object else ('held_receiving_pose' if human_mode=='held_receive' else 'independent_shared_workspace_actor'),sequence_completed=planner.completed_at is not None,completed_at=planner.completed_at,sequence_failure=planner.failure,
                full_HRI_success=False,physical_handover_success=False,physical_pickup=False,transfer_object=env.transfer_object,physical_package_transfer_attempted=False,object_attachment=False,human_contact_metrics=env.contact_meter.summary(),human_mesh='MakeHuman CC0 skinned mesh with bone-wise mesh collisions',human_profile=human_profile,human_action=human_action,robot_cameras=['robot_head','left_wrist','right_wrist'],camera_hz=camera_hz,source_sha256=hashes,
                model_sha256=hashlib.sha256(xml.read_bytes()).hexdigest(),last_ik=env.last_ik,rendered=bool(images))
    (out/'report.json').write_text(json.dumps(report,indent=2));print(json.dumps(dict(path=str(out),**report),indent=2));return out


def replay(out):
    out=Path(out);config=json.loads((out/'execution.json').read_text()) if (out/'execution.json').exists() else dict(profile='legacy')
    config.setdefault('ready_reset',False)
    env=WorkcellEnv(out/'scene.xml',**{k:v for k,v in config.items() if k!='version'})
    actions=json.loads((out/'actions.json').read_text());errors=dict(qpos=0.,qvel=0.,mocap_pos=0.,mocap_quat=0.,time=0.)
    with h5py.File(out/'trajectory.h5') as f:
        if not np.array_equal(env.data.qpos,f['initial_qpos'][:]) or not np.array_equal(env.data.qvel,f['initial_qvel'][:]):raise AssertionError('Initial state differs')
        for i,action in enumerate(actions):
            # Validate both actors BEFORE commands, including the initial human pose.
            for key in errors:
                expected=f[key][i];actual=getattr(env.data,key)
                errors[key]=max(errors[key],float(np.max(np.abs(expected-actual))))
            env.step(action)
        for key in errors:
            if 'terminal_'+key in f:errors[key]=max(errors[key],float(np.max(np.abs(f['terminal_'+key][()]-getattr(env.data,key)))))
    result=dict(steps=len(actions),**{'maximum_'+key+'_error':v for key,v in errors.items()},passed=all(v<1e-8 for v in errors.values()),human_terminal_checked=(out/'execution.json').exists())
    (out/'replay.json').write_text(json.dumps(result,indent=2));print(json.dumps(result));return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seconds',type=float,default=22);p.add_argument('--replay')
    p.add_argument('--object-kind',choices=['fork','packages'],default='fork');p.add_argument('--ik-interpolation',action='store_true',help='Experimental; measured peak jerk regressed, disabled by default');p.add_argument('--human-profile',default='adult_170_medium');p.add_argument('--human-action',default='reach_hold');p.add_argument('--rendezvous-motion',choices=['linear','minimum_jerk'],default='minimum_jerk');p.add_argument('--camera-hz',type=float,default=5)
    p.add_argument('--profile',choices=['legacy','smooth','faster'],default='smooth');p.add_argument('--human-delay',type=float,default=0.)
    p.add_argument('--human-pause',type=float,default=0.);p.add_argument('--no-render',action='store_true');p.add_argument('--human-mode',choices=['independent','held_receive'],default='independent');p.add_argument('--receive-object',help='Receiving mode: wait for a measured physical grasp of this free body');a=p.parse_args()
    replay(a.replay) if a.replay else record(a.seconds,a.profile,a.human_delay,a.human_pause,not a.no_render,a.receive_object,a.human_mode,human_profile=a.human_profile,human_action=a.human_action,rendezvous_motion=a.rendezvous_motion,camera_hz=a.camera_hz,interpolate_ik=a.ik_interpolation,object_kind=a.object_kind)
