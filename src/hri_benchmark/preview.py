"""Technical saved-state visualization; visual acceptance remains with the user."""
import argparse
import json
from pathlib import Path
import h5py
import mujoco
import numpy as np
from PIL import Image, ImageDraw
from .run import STATE_SPEC

def render(folder, stride=5, width=640, height=480):
    folder=Path(folder);web=folder/"web";web.mkdir(exist_ok=True)
    m=mujoco.MjModel.from_xml_path(str(folder/"scene.xml"));d=mujoco.MjData(m)
    frames=[]
    with h5py.File(folder/"episode.h5") as f, mujoco.Renderer(m,height=height,width=width) as renderer:
        options=mujoco.MjvOption();options.geomgroup[3]=0
        for i in range(0,len(f["state"]),stride):
            mujoco.mj_setState(m,d,f["state"][i],STATE_SPEC);mujoco.mj_forward(m,d)
            renderer.update_scene(d,camera="overview",scene_option=options)
            if width<=320:
                renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW]=False
                renderer.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION]=False
            frame=Image.fromarray(renderer.render());draw=ImageDraw.Draw(frame)
            draw.rectangle((0,0,width,44),fill="#14202c")
            draw.text((8,5),f"G1 + W01 | assisted | t={d.time:.2f}s",fill="white")
            draw.text((8,24),f"{f['stage'][i].decode()} | review pending | playback",fill="#ffd080")
            if i==0:frame.save(web/"initial.png")
            frames.append(frame)
        frames[-1].save(web/"terminal.png")
        # A portable GIF avoids reliance on host ffmpeg or browser video codecs.
        frames[0].save(web/"episode.gif",save_all=True,append_images=frames[1:],duration=round(stride*20),loop=0)
        # Raw RGB-D samples and calibrated camera metadata for a data-pipeline example.
        samples=[0,len(f["state"])//2,len(f["state"])-1]
        images=[];depths=[];extrinsics=[]
        for i in samples:
            mujoco.mj_setState(m,d,f["state"][i],STATE_SPEC);mujoco.mj_forward(m,d)
            renderer.update_scene(d,camera="robot_head",scene_option=options)
            if width<=320:
                renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW]=False
                renderer.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION]=False
            images.append(renderer.render().copy())
            renderer.enable_depth_rendering();depths.append(renderer.render().copy());renderer.disable_depth_rendering()
            camera=m.camera("robot_head").id
            extrinsics.append(np.r_[d.cam_xpos[camera],d.cam_xmat[camera]])
        np.savez_compressed(web/"rgbd_samples.npz",frame_indices=samples,rgb=images,depth_m=depths,camera_world_pose=extrinsics)
        camera=m.camera("robot_head").id;fy=height/(2*np.tan(np.deg2rad(m.cam_fovy[camera])/2))
        (web/"camera.json").write_text(json.dumps({"camera":"robot_head","width":width,"height":height,"K":[[fy,0,width/2],[0,fy,height/2],[0,0,1]],"extrinsic_convention":"camera-to-world: xyz then row-major R; MuJoCo camera looks along -Z, +Y up","depth":"linear camera-depth metres from MuJoCo Renderer; only 3 frames, not full-rate RGB-D"},indent=2))
    (web/"index.html").write_text('''<!doctype html><html><meta charset="utf-8"><title>HRI prototype review</title><style>body{background:#12202b;color:#eee;font:17px system-ui;max-width:960px;margin:32px auto}img{width:100%}a{color:#8ccfff}pre{white-space:pre-wrap;background:#203440;padding:18px}</style><h1>G1 + Sharpa W01 · H1-01 coordination slice</h1><p>Saved-state playback. Anchored robot, kinematic human, assisted grasp. Visual review pending. This is not full H1-01 or validated dexterous grasping.</p><img src="episode.gif"><p><a href="../report.json">Automatic metrics</a> · <a href="../episode.h5">HDF5 episode</a> · <a href="rgbd_samples.npz">RGB-D samples</a></p></html>''')
    print(web/"index.html")

def viewer(folder, seconds=None):
    import time
    import mujoco.viewer
    folder=Path(folder);m=mujoco.MjModel.from_xml_path(str(folder/"scene.xml"));d=mujoco.MjData(m)
    with h5py.File(folder/"episode.h5") as f, mujoco.viewer.launch_passive(m,d) as v:
        v.cam.lookat[:]=[.4,-.1,.9];v.cam.distance=2.4;v.cam.azimuth=135;v.cam.elevation=-20
        start=time.monotonic()
        while v.is_running() and (seconds is None or time.monotonic()-start<seconds):
            i=int((time.monotonic()-start)/.02)%len(f["state"])
            mujoco.mj_setState(m,d,f["state"][i],STATE_SPEC);mujoco.mj_forward(m,d);v.sync();time.sleep(.02)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("folder");p.add_argument("--viewer",action="store_true");p.add_argument("--seconds",type=float);p.add_argument("--stride",type=int,default=5);p.add_argument("--width",type=int,default=640);p.add_argument("--height",type=int,default=480)
    a=p.parse_args();viewer(a.folder,a.seconds) if a.viewer else render(a.folder,a.stride,a.width,a.height)
