"""Render the recorded floating reach at 1x, with whole-body and arm views."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess

import h5py
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial.transform import Rotation

from hri_benchmark.dining_food import FoodPresentation
from hri_benchmark.arm_posture import elbow_geometry


def render(study, name, output):
    study, output = Path(study), Path(output)
    episode = study/name
    report = json.loads((episode/'report.json').read_text())
    if not report['free_base_maneuver_passed']:
        raise ValueError('Only passed maneuvers enter this review export')
    if hashlib.sha256((study/'scene.xml').read_bytes()).hexdigest() != report['scene_sha256']:
        raise ValueError('Scene changed')
    output.mkdir(parents=True, exist_ok=True)
    m = mujoco.MjModel.from_xml_path(str(study/'scene.xml')); d = mujoco.MjData(m)
    m.vis.quality.offsamples = 0
    renderer = mujoco.Renderer(m, width=640, height=480)
    option = mujoco.MjvOption(); option.geomgroup[3:5] = 0; option.sitegroup[:] = 0
    food = FoodPresentation(m)
    cameras = []
    for lookat, distance, azimuth, elevation in [([.5,-.40,.76],2.05,100,-7),([.45,-.25,1.04],1.22,160,-12)]:
        cam = mujoco.MjvCamera(); cam.lookat[:] = lookat
        cam.distance = distance; cam.azimuth = azimuth; cam.elevation = elevation
        cameras.append(cam)
    font = ImageFont.load_default(size=18)
    with h5py.File(episode/'trajectory.h5') as f:
        rows = {k:f[k][:] for k in ('time','qpos','qvel','mocap_pos','mocap_quat')}
    q = rows['qpos']; base = m.joint('robot_floating_base').qposadr[0]
    rotations = Rotation.from_quat(q[:,base+3:base+7], scalar_first=True)
    yaw_change = np.degrees((rotations*rotations[0].inv()).as_rotvec()[:,2])
    yawqa = m.joint('left_shoulder_yaw_joint').qposadr[0]
    bend, elevation = [], []
    for row in q:
        d.qpos[:] = row; mujoco.mj_kinematics(m,d)
        s,e,w = [d.xpos[m.body('left_'+n+'_link').id].copy() for n in ('shoulder_yaw','elbow','wrist_pitch')]
        bend.append(np.degrees(elbow_geometry(s,e,w)['bend_rad']))
        elevation.append(np.degrees(np.arccos(np.clip(-(e-s)[2]/np.linalg.norm(e-s),-1,1))))
    metrics = dict(actual_peak_base_translation_from_reset_m=np.max(abs(q[:,base:base+3]-q[0,base:base+3]),axis=0).tolist(),
                   actual_peak_base_yaw_change_deg=float(np.max(abs(yaw_change))),
                   actual_peak_left_shoulder_yaw_deg=float(np.degrees(abs(q[:,yawqa])).max()),
                   actual_minimum_left_elbow_bend_deg=float(min(bend)),
                   actual_maximum_upper_arm_elevation_deg=float(max(elevation)))
    (output/'measured_motion.json').write_text(json.dumps(metrics, indent=2))
    ffmpeg = os.environ.get('FFMPEG_BINARY') or shutil.which('ffmpeg')
    if not ffmpeg: raise RuntimeError('Install ffmpeg or set FFMPEG_BINARY')
    fps = 20
    process = subprocess.Popen([ffmpeg,'-y','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24',
        '-s','1280x560','-r',str(fps),'-i','-','-an','-c:v','libx264','-threads','2',
        '-preset','fast','-crf','22','-pix_fmt','yuv420p','-movflags','+faststart',str(output/'floating_reach.mp4')],stdin=subprocess.PIPE)
    frame_map=[]
    for frame,t in enumerate(np.arange(0,report['duration_s']-.00001,1/fps)):
        i = int(np.argmin(abs(rows['time']-t)))
        d.time=float(rows['time'][i]);d.qpos[:]=q[i];d.qvel[:]=rows['qvel'][i]
        d.mocap_pos[:]=rows['mocap_pos'];d.mocap_quat[:]=rows['mocap_quat']
        mujoco.mj_forward(m,d);food.apply(d)
        canvas=Image.new('RGB',(1280,560),'#132a38')
        for col,cam in enumerate(cameras):
            renderer.update_scene(d,camera=cam,scene_option=option)
            canvas.paste(Image.fromarray(renderer.render()),(col*640,40))
        draw=ImageDraw.Draw(canvas)
        phase='Balance observation' if t<.5 else 'Reach + wrist alignment' if t<6.5 else 'Pregrasp observation' if t<7 else 'Empty-hand return'
        draw.text((12,10),f'FLOATING BASE | {t:04.1f} s | {phase} | 1x simulation time',font=font,fill='white')
        draw.text((12,530),'Unactuated pelvis; torque-controlled legs. Free reach only: no pickup. Diners held at an observed snapshot.',font=font,fill='white')
        process.stdin.write(np.asarray(canvas).tobytes())
        frame_map.append(dict(video_time_s=float(t),state_index=i,simulation_time_s=float(d.time)))
        if frame in (0,70,130,200):canvas.save(output/f'frame_{frame:03}.jpg')
        if frame==130:canvas.save(output/'floating_reach.jpg')
        if frame%40==0:print('RENDER',frame,flush=True)
    process.stdin.close()
    if process.wait(): raise RuntimeError('ffmpeg failed')
    renderer.close()
    (output/'presentation.json').write_text(json.dumps(food.metadata(),indent=2))
    (output/'frame_map.json').write_text(json.dumps(frame_map,indent=2))
    print(json.dumps(metrics,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('study');p.add_argument('name');p.add_argument('output')
    a=p.parse_args();render(a.study,a.name,a.output)
