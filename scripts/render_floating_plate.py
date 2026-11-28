"""Export an audited complete cycle, mounted RGB/depth/segmentation, and frame maps."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time

import h5py
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from hri_benchmark.dining_food import FoodPresentation

LABELS = dict(wait_clear='Observe diners and wait for clearance',left_ready='Approach returned plate',
    left_lower='Lower to the plate rim',left_insert='Insert supporting fingers',left_close='Close left grasp',
    left_lift='Lift plate',left_carry='Bring plate to the supporting hand',right_ready='Position right hand',
    right_insert='Insert right supporting fingers',right_close='Establish two-hand support',
    supported_turn='Turn toward the cart with two-hand support',dual_carry='Carry above the cart',
    dual_lower_cart='Lower onto the cart',dual_release='Release after measured cart support',
    left_clear_cart='Clear the left hand',right_clear_cart='Clear the right hand',both_withdraw='Withdraw and lower both arms')


def writer(ffmpeg, path, width, height, fps):
    return subprocess.Popen([ffmpeg,'-y','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24',
        '-s',f'{width}x{height}','-r',str(fps),'-i','-','-an','-c:v','libx264','-threads','2',
        '-preset','fast','-crf','22','-pix_fmt','yuv420p','-movflags','+faststart',str(path)],stdin=subprocess.PIPE)


def render(study, name, output, review_only=False):
    p=Path(study);episode=p/name;out=Path(output)
    report=json.loads((episode/'report.json').read_text());audit=json.loads((episode/'independent_audit.json').read_text())
    if not audit['complete_one_plate_verified']:raise ValueError('Complete audited from-reset execution required')
    if not (audit.get('idle_pose')or{}).get('passed'):
        raise ValueError('Measured lowered-arm completion required for this review export')
    if hashlib.sha256((p/'scene.xml').read_bytes()).hexdigest()!=audit['scene_sha256']:raise ValueError('Scene changed')
    if hashlib.sha256((episode/'trajectory.h5').read_bytes()).hexdigest()!=audit['trajectory_sha256']:raise ValueError('Recording changed')
    human=json.loads((episode/'dining_motion_report.json').read_text())
    if not human['passed']:raise ValueError('Recorded human motion audit required')
    from replay_example import relocate
    with tempfile.TemporaryDirectory(prefix='hri-floating-render-') as folder:
        scene=Path(folder)/'scene.xml';relocate(p/'scene.xml',scene)
        m=mujoco.MjModel.from_xml_path(str(scene))
    if review_only:
        prior=json.loads((out/'render_manifest.json').read_text())
        if prior['trajectory_sha256']!=audit['trajectory_sha256'] or prior['scene_sha256']!=audit['scene_sha256']:
            raise ValueError('Review-only refresh requires the same audited recording')
        backup=out.parent/(out.name+'_previous_views')/str(time.time_ns());backup.mkdir(parents=True)
        for source in [out/'floating_plate.mp4',out/'metadata.json',out/'render_manifest.json',out/'frame_map.json',*out.glob('*.jpg')]:
            shutil.copyfile(source,backup/source.name)
    out.mkdir(parents=True,exist_ok=review_only);d=mujoco.MjData(m)
    m.vis.quality.offsamples=0;option=mujoco.MjvOption();option.geomgroup[3:5]=0;option.sitegroup[:]=0
    wide=mujoco.Renderer(m,width=640,height=480);mounted=mujoco.Renderer(m,width=320,height=240);food=FoodPresentation(m)
    from OpenGL.GL import glGetString, GL_RENDERER, GL_VENDOR
    renderer_info=dict(renderer=glGetString(GL_RENDERER).decode(),vendor=glGetString(GL_VENDOR).decode())
    print('GRAPHICS',renderer_info,flush=True)
    cameras=['robot_head','left_wrist','right_wrist'];font=ImageFont.load_default(size=18);smallfont=ImageFont.load_default(size=14)
    widecam=mujoco.MjvCamera();widecam.lookat[:]=[.65,-.30,.77];widecam.distance=2.35;widecam.azimuth=100;widecam.elevation=-12
    detail=mujoco.MjvCamera();detail.distance=.85;detail.azimuth=155;detail.elevation=-30
    ffmpeg=os.environ.get('FFMPEG_BINARY')or shutil.which('ffmpeg')
    if not ffmpeg:raise RuntimeError('Set FFMPEG_BINARY or install ffmpeg')
    fps=20;main=writer(ffmpeg,out/'floating_plate.mp4',1280,560,fps);cams=None if review_only else writer(ffmpeg,out/'robot_cameras.mp4',960,300,fps)
    exports=out/'camera_frames';exports.mkdir(exist_ok=review_only);mapping=[];camera_records=json.loads((out/'camera_frames.json').read_text())if review_only else [];posters=set();plate=m.body('dish_returned_plate').id
    geometry=[dict(id=g,name=m.geom(g).name,body_id=int(m.geom_bodyid[g]),body=m.body(int(m.geom_bodyid[g])).name,collision_enabled=bool(m.geom_contype[g]or m.geom_conaffinity[g]))for g in range(m.ngeom)]
    metadata=dict(rgb_resolution=[320,240],rgb_video_hz=20,rgb_depth_segmentation_hz=5,
        graphics=renderer_info,
        review_cameras=dict(wide=dict(distance_m=2.35,azimuth_deg=100,elevation_deg=-12),detail=dict(distance_m=.85,azimuth_deg=155,elevation_deg=-30)),
        depth_units='meters along camera forward axis',segmentation_channels=['MuJoCo object id','MuJoCo object type'],
        camera_coordinates='MuJoCo camera: +X right, +Y up, -Z forward; OpenCV transform also supplied',
        geometry=geometry,bodies=[dict(id=b,name=m.body(b).name,mocap_id=int(m.body_mocapid[b]))for b in range(m.nbody)],
        joints=[dict(id=j,name=m.joint(j).name,qpos_address=int(m.jnt_qposadr[j]),dof_address=int(m.jnt_dofadr[j]),range=m.jnt_range[j].tolist())for j in range(m.njnt)],
        actuators=[dict(id=i,name=m.actuator(i).name,joint_id=int(m.actuator_trnid[i,0]),effort_range=m.actuator_forcerange[i].tolist())for i in range(m.nu)],
        food_presentation=food.metadata(),human_model='scripted kinematic MakeHuman bodies with collision meshes; incidental attached forks',
        task_scope='one returned plate; left pickup and bimanual cart placement; no one-handed takeover claim')
    with h5py.File(episode/'trajectory.h5')as f:
        times=f['time'][:];duration=float(f['terminal_time'][()])-float(times[0]);frame_times=np.arange(0,duration,1/fps)
        for frame,video_t in enumerate(frame_times):
            i=int(np.clip(np.searchsorted(times,float(times[0])+video_t),0,len(times)-1))
            d.time=float(times[i])
            for key in ('qpos','qvel','ctrl','mocap_pos','mocap_quat'):getattr(d,key)[:]=f[key][i]
            mujoco.mj_forward(m,d);food.apply(d);phase=f['phase'][i].decode();label=LABELS.get(phase,phase)
            detail.lookat[:]=d.xpos[plate]+[-.02,-.04,.075]
            canvas=Image.new('RGB',(1280,560),'#132a38')
            for column,cam in enumerate((widecam,detail)):
                wide.update_scene(d,camera=cam,scene_option=option);canvas.paste(Image.fromarray(wide.render()),(640*column,40))
            draw=ImageDraw.Draw(canvas);draw.text((12,10),f'H1-03 / ONE PLATE | {video_t:05.1f} s | {label} | 1x',font=font,fill='white')
            draw.text((12,531),'Floating base | Moving diners | Bimanual placement | Whole body (left) and object detail (right)',font=smallfont,fill='white')
            main.stdin.write(np.asarray(canvas).tobytes())
            camcanvas=Image.new('RGB',(960,300),'#132a38');cdraw=ImageDraw.Draw(camcanvas)
            cdraw.text((10,8),f'{video_t:05.1f} s | {label} | robot-mounted cameras, 1x',font=smallfont,fill='white')
            for column,cam in enumerate([]if review_only else cameras):
                mounted.update_scene(d,camera=cam,scene_option=option);rgb=mounted.render().copy();camcanvas.paste(Image.fromarray(rgb),(column*320,30));cdraw.text((column*320+8,275),cam,font=smallfont,fill='white')
                if frame%4==0:
                    stem=f'{frame:06d}_{cam}';Image.fromarray(rgb).save(exports/(stem+'.png'))
                    mounted.enable_depth_rendering();depth=mounted.render().astype('f4');mounted.disable_depth_rendering()
                    mounted.enable_segmentation_rendering();seg=mounted.render().astype('i4');mounted.disable_segmentation_rendering()
                    np.savez_compressed(exports/(stem+'.npz'),depth_m=depth,segmentation=seg)
                    cid=m.camera(cam).id;C=d.cam_xmat[cid].reshape(3,3);P=d.cam_xpos[cid];opencv=np.diag([1.,-1.,-1.])@C.T
                    focal=120./np.tan(np.radians(m.cam_fovy[cid])/2)
                    camera_records.append(dict(video_time_s=float(video_t),simulation_time_s=float(d.time),state_index=i,camera=cam,
                        body=m.body(int(m.cam_bodyid[cid])).name,rgb=str(Path('camera_frames')/(stem+'.png')),
                        depth_segmentation=str(Path('camera_frames')/(stem+'.npz')),
                        K=[[focal,0.,160.],[0.,focal,120.],[0.,0.,1.]],position_world_m=P.tolist(),rotation_world_from_camera=C.tolist(),
                        rotation_camera_from_world_opencv=opencv.tolist(),translation_camera_from_world_opencv=(-opencv@P).tolist()))
            if cams is not None:cams.stdin.write(np.asarray(camcanvas).tobytes())
            mapping.append(dict(video_time_s=float(video_t),simulation_time_s=float(d.time),state_index=i,phase=phase))
            if phase not in posters and (phase in ('left_lift','supported_turn','dual_lower_cart','both_withdraw')or frame==0):
                canvas.save(out/(phase+'.jpg'));posters.add(phase)
            if phase=='dual_carry'and phase not in posters:canvas.save(out/'floating_plate.jpg');posters.add(phase)
            if frame==len(frame_times)-1:canvas.save(out/'final_pose.jpg')
            if frame%100==0:print('RENDER',frame,'/',len(frame_times),phase,flush=True)
    for process in ((main,)if cams is None else(main,cams)):
        process.stdin.close()
        if process.wait():raise RuntimeError('ffmpeg failed')
    wide.close();mounted.close();(out/'frame_map.json').write_text(json.dumps(mapping));(out/'camera_frames.json').write_text(json.dumps(camera_records));(out/'metadata.json').write_text(json.dumps(metadata,indent=2))
    (out/'render_manifest.json').write_text(json.dumps(dict(scene_sha256=audit['scene_sha256'],trajectory_sha256=audit['trajectory_sha256'],fps=fps,duration_s=duration,frame_count=len(mapping),camera_sample_count=len(camera_records),food_presentation=food.metadata()),indent=2))
    print('RENDER COMPLETE',out,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('study');p.add_argument('name');p.add_argument('output')
    p.add_argument('--review-only',action='store_true',help='Refresh external review views, back up previous views and preserve mounted-camera exports')
    a=p.parse_args();render(a.study,a.name,a.output,a.review_only)
