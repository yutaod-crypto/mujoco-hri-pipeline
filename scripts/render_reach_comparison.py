"""Render paired recorded states at simulation speed, with explicit endpoint holds."""
import argparse,json,hashlib,subprocess,os,shutil
from pathlib import Path
import numpy as np,h5py,mujoco
from PIL import Image,ImageDraw
from hri_benchmark.dining_food import FoodPresentation


def render(baseline,candidate,output):
    baseline=Path(baseline);candidate=Path(candidate);out=Path(output);report=json.loads((out/'comparison.json').read_text())
    if not report['passed']:raise ValueError('Comparison verification failed')
    m=mujoco.MjModel.from_xml_path(str(candidate/'scene.xml'));d=mujoco.MjData(m);m.vis.quality.offsamples=0
    renderer=mujoco.Renderer(m,width=640,height=360);sensor=mujoco.Renderer(m,width=320,height=240);food=FoodPresentation(m);option=mujoco.MjvOption();option.geomgroup[3:5]=0;option.sitegroup[:]=0
    cam=mujoco.MjvCamera();cam.lookat[:]=[.45,-.25,1.04];cam.distance=1.22;cam.azimuth=160;cam.elevation=-12
    records={}
    for name,path in [('baseline',baseline),('new',candidate)]:
        with h5py.File(path/'trajectory.h5')as f:records[name]={k:f[k][:]for k in ('time','qpos','qvel','ctrl_before_command','mocap_pos','mocap_quat')}
        records[name]['phases']=[x['phase']for x in json.loads((path/'measurements.json').read_text())]
    def restore(name,index):
        row=records[name];d.time=float(row['time'][index])
        for k in ('qpos','qvel','mocap_pos','mocap_quat'):getattr(d,k)[:]=row[k][index]
        d.ctrl[:]=row['ctrl_before_command'][index];mujoco.mj_forward(m,d);food.apply(d)
    duration=max(x['clip_end_s']-x['clip_start_s']for x in report['metrics'].values());fps=12.5
    ffmpeg=os.environ.get('FFMPEG_BINARY') or shutil.which('ffmpeg')
    if not ffmpeg:raise RuntimeError('Install ffmpeg or set FFMPEG_BINARY to its executable path')
    cmd=[ffmpeg,'-y','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24','-s','1280x720','-r',str(fps),'-i','-','-an','-c:v','libx264','-threads','2','-preset','fast','-crf','22','-pix_fmt','yuv420p','-movflags','+faststart',str(out/'reach_comparison.mp4')]
    process=subprocess.Popen(cmd,stdin=subprocess.PIPE);frame_map=[]
    for frame,t in enumerate(np.arange(0,duration+.04,1/fps)):
        canvas=Image.new('RGB',(1280,720));draw=ImageDraw.Draw(canvas);mapping=dict(video_time_s=float(t))
        for col,name in enumerate(('baseline','new')):
            metric=report['metrics'][name];actual=min(metric['clip_start_s']+t,metric['clip_end_s']);index=int(np.argmin(abs(records[name]['time']-actual)));restore(name,index)
            renderer.update_scene(d,camera='front',scene_option=option);canvas.paste(Image.fromarray(renderer.render()),(col*640,0));renderer.update_scene(d,camera=cam,scene_option=option);canvas.paste(Image.fromarray(renderer.render()),(col*640,360));draw.rectangle((col*640,0,col*640+640,33),fill='#18313f')
            label='PREVIOUS'if name=='baseline'else'NEW PLANNER';hold=' | endpoint held'if metric['clip_start_s']+t>metric['clip_end_s']else''
            draw.text((col*640+10,10),f'{label} | sim {d.time:.2f}s | {records[name]["phases"][index]}{hold}',fill='white');mapping[name]=dict(state_index=index,simulation_time_s=float(d.time),endpoint_hold=bool(hold))
        process.stdin.write(np.asarray(canvas).tobytes());frame_map.append(mapping)
        if frame==50:canvas.save(out/'reach_comparison.jpg')
        if frame%50==0:print('VIDEO',frame,round(t,2),flush=True)
    process.stdin.close()
    if process.wait():raise RuntimeError('ffmpeg failed')
    # Export synchronized mounted views for the NEW local run only; baseline
    # mounted data remains in its original full recording.
    row=records['new'];indices=np.arange(0,len(row['time']),5);camera_names=('robot_head','left_wrist','right_wrist')
    with h5py.File(out/'robot_cameras.h5','w')as f,h5py.File(out/'food_visual_ground_truth.h5','w')as food_truth:
        f['state_index']=indices;f['time']=row['time'][indices];f.attrs['clock']='Stored pre-action simulation time; mounted views at 10 Hz';f.attrs['scope']='New approach/pickup checkpoint continuation'
        food_ids=[binding['geom_id']for binding in food.bindings]
        food_truth['state_index']=indices;food_truth['time']=row['time'][indices];food_truth['geom_ids']=food_ids
        food_truth.attrs['presentation']=json.dumps(food.metadata())
        food_truth.attrs['scope']='Rendered decorative food only; collision-disabled, not physical object motion'
        food_truth.create_dataset('position_world_m',(len(indices),len(food_ids),3),dtype='f8')
        food_truth.create_dataset('rotation_world',(len(indices),len(food_ids),3,3),dtype='f8')
        for name in camera_names:
            g=f.create_group(name);cid=m.camera(name).id;fy=120/np.tan(np.radians(m.cam_fovy[cid])/2);g['K']=[[fy,0,159.5],[0,fy,119.5],[0,0,1]]
            for field,shape,dtype in [('rgb',(240,320,3),'u1'),('depth_m',(240,320),'f4'),('segmentation',(240,320,2),'i4'),('T_world_from_camera_optical',(4,4),'f8')]:g.create_dataset(field,(len(indices),*shape),dtype=dtype,compression='gzip',compression_opts=1)
        for j,index in enumerate(indices):
            restore('new',index)
            food_truth['position_world_m'][j]=d.geom_xpos[food_ids]
            food_truth['rotation_world'][j]=d.geom_xmat[food_ids].reshape(len(food_ids),3,3)
            for name in camera_names:
                sensor.update_scene(d,camera=name,scene_option=option);g=f[name];g['rgb'][j]=sensor.render();sensor.enable_depth_rendering();g['depth_m'][j]=sensor.render();sensor.disable_depth_rendering();sensor.enable_segmentation_rendering();g['segmentation'][j]=sensor.render();sensor.disable_segmentation_rendering();cid=m.camera(name).id;T=np.eye(4);T[:3,:3]=d.cam_xmat[cid].reshape(3,3)@np.diag([1,-1,-1]);T[:3,3]=d.cam_xpos[cid];g['T_world_from_camera_optical'][j]=T
            if j%25==0:print('CAMERAS',j,'of',len(indices),flush=True)
    (out/'frame_map.json').write_text(json.dumps(frame_map,separators=(',',':')));(out/'presentation.json').write_text(json.dumps(food.metadata(),indent=2))
    manifest=dict(scope=report['scope'],playback_speed=1.,fps=fps,frames=len(frame_map),camera_frames=len(indices),camera_hz=10,camera_names=camera_names,complete_handover=False,human_review='pending',artifact_sha256={name:hashlib.sha256((out/name).read_bytes()).hexdigest()for name in ('comparison.json','reach_comparison.mp4','frame_map.json','robot_cameras.h5','food_visual_ground_truth.h5','presentation.json')})
    (out/'review_manifest.json').write_text(json.dumps(manifest,indent=2));renderer.close();sensor.close();print('EXPORTED',out,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('baseline');p.add_argument('candidate');p.add_argument('output');a=p.parse_args();render(a.baseline,a.candidate,a.output)
