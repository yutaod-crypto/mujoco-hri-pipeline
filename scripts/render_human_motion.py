"""Show the complete receiving arm from two synchronized external cameras."""
import argparse,json
from pathlib import Path
import h5py,mujoco,numpy as np
from PIL import Image,ImageDraw
from scipy.spatial.transform import Rotation as R

def render(episode):
    out=Path(episode);spec=json.loads((out/'execution.json').read_text())['receiver']
    m=mujoco.MjModel.from_xml_path(str(out/'scene.xml'));d=mujoco.MjData(m)
    m.vis.global_.offheight=max(m.vis.global_.offheight,600)
    renderer=mujoco.Renderer(m,width=480,height=600)
    opt=mujoco.MjvOption();opt.geomgroup[3:5]=0;opt.sitegroup[:]=0
    origin=np.array(spec['human_origin']);target=origin+[-.18,-.10,1.15]
    views=[('Front: shoulder, elbow and wrist',origin+[-1.35,-.60,1.48]),
           ('Side: elbow bend and forearm',origin+[.15,-1.45,1.40])]
    cid=m.camera('hand_closeup').id;m.cam_fovy[cid]=48.;frames=[];index=[];seen=set()
    measurements=json.loads((out/'measurements.json').read_text())
    with h5py.File(out/'trajectory.h5') as f:
        terminal_time=float(f['terminal_time'][()])
        for i in sorted(set(range(0,len(f['time']),5))|{len(f['time'])-1}):
            for k in ('qpos','qvel','mocap_pos','mocap_quat'):getattr(d,k)[:]=f[k][i]
            d.time=float(f['time'][i]);mujoco.mj_forward(m,d);panels=[]
            for label,position in views:
                z=position-target;z/=np.linalg.norm(z);x=np.cross([0,0,1],z);x/=np.linalg.norm(x);y=np.cross(z,x)
                m.cam_pos[cid]=position;m.cam_quat[cid]=R.from_matrix(np.column_stack([x,y,z])).as_quat(scalar_first=True)
                # Camera transforms must be recomputed after changing extrinsics.
                mujoco.mj_camlight(m,d)
                renderer.update_scene(d,camera='hand_closeup',scene_option=opt)
                im=Image.fromarray(renderer.render());draw=ImageDraw.Draw(im);draw.rectangle((0,0,480,43),fill='#132d35')
                draw.text((10,5),label,fill='white');draw.text((10,24),f't={d.time:.2f}s | {measurements[i]["phase"].replace("_"," ")}',fill='white');panels.append(im)
            frame=Image.new('RGB',(960,600));frame.paste(panels[0],(0,0));frame.paste(panels[1],(480,0));frames.append(frame)
            phase=measurements[i]['phase'];index.append(dict(frame=len(frames)-1,state_index=i,time_s=d.time,phase=phase))
            if phase not in seen:frame.save(out/('human_'+phase+'.png'));seen.add(phase)
    durations=[round(1000*((index[i+1]['time_s'] if i+1<len(index) else terminal_time)-row['time_s'])) for i,row in enumerate(index)]
    renderer.close();frames[0].save(out/'human_motion.webp',save_all=True,append_images=frames[1:],duration=durations,loop=0,quality=82,method=4)
    frames[0].save(out/'human_motion_initial.png');frames[-1].save(out/'human_motion_terminal.png')
    (out/'human_motion_frames.json').write_text(json.dumps(index,indent=2)+'\n')
    (out/'human_motion_cameras.json').write_text(json.dumps(dict(role='External human-motion review views; not robot cameras',vertical_field_of_view_degrees=48.,target_world_m=target.tolist(),views=[dict(label=k,position_world_m=v.tolist()) for k,v in views]),indent=2)+'\n')
    print('Human motion views:',out,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('episode');a=p.parse_args();render(a.episode)
