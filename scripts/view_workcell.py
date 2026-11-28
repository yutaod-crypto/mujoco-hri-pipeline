"""Interactive saved-state viewer for v1 hand or workcell recordings."""
import argparse,time
from pathlib import Path
import h5py,mujoco,mujoco.viewer
import numpy as np
p=argparse.ArgumentParser();p.add_argument('episode');p.add_argument('--speed',type=float,default=1.);a=p.parse_args();
if not np.isfinite(a.speed) or a.speed<=0:raise ValueError('Playback speed must be positive')
folder=Path(a.episode)
m=mujoco.MjModel.from_xml_path(str(folder/'scene.xml'));d=mujoco.MjData(m)
with h5py.File(folder/'trajectory.h5') as f:
    q=f['qpos'][:];v=f['qvel'][:];t=f['time'][:];mp=f['mocap_pos'][:] if 'mocap_pos' in f else None;mq=f['mocap_quat'][:] if 'mocap_quat' in f else None
    duration=float(f['terminal_time'][()])-t[0] if 'terminal_time' in f else t[-1]-t[0]+float(f.attrs.get('control_dt',.02))
    if not len(t) or duration<=0:raise ValueError('No playable interval')
with mujoco.viewer.launch_passive(m,d) as viewer:
    print('Interactive viewer started',flush=True)
    viewer.opt.geomgroup[3:5]=0
    viewer.cam.type=mujoco.mjtCamera.mjCAMERA_FIXED;viewer.cam.fixedcamid=m.camera('front' if mp is not None else 'hand').id
    start=time.monotonic()
    while viewer.is_running():
        play_time=t[0]+((time.monotonic()-start)*a.speed)%duration
        i=int(np.clip(np.searchsorted(t,play_time,side='right')-1,0,len(t)-1))
        with viewer.lock():
            d.qpos[:]=q[i];d.qvel[:]=v[i];d.time=t[i]
            if mp is not None:d.mocap_pos[:]=mp[i];d.mocap_quat[:]=mq[i]
            mujoco.mj_forward(m,d)
        viewer.sync();time.sleep(.01)
