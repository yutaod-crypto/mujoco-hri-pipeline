"""Publish a clearly scoped component preview from a passing, freshly replayed run.

All three robot-camera streams share stored simulation timestamps. This exporter
plays saved states; it is not the independent control-replay check.
"""
import argparse,hashlib,html,json,os
from pathlib import Path
import h5py,mujoco,numpy as np
from PIL import Image,ImageDraw


def export(episode,sensors=True):
    out=Path(episode).resolve();report=json.loads((out/'report.json').read_text());replay=json.loads((out/'replay_report.json').read_text())
    if not report['component_passed'] or not replay['passed']:raise ValueError('Main review requires a component pass and fresh control replay')
    for name in ('scene.xml','trajectory.h5','actions.json'):
        digest=hashlib.sha256((out/name).read_bytes()).hexdigest()
        if digest!=replay['artifact_sha256'][name] or digest!=report['artifact_sha256'][name]:raise ValueError('Evidence artifacts changed: '+name)
    m=mujoco.MjModel.from_xml_path(str(out/'scene.xml'));d=mujoco.MjData(m)
    from hri_benchmark.observations import metadata
    (out/'render_metadata.json').write_text(json.dumps(metadata(m),indent=2)+'\n')
    option=mujoco.MjvOption();option.geomgroup[3:5]=0;option.sitegroup[:]=0
    m.vis.quality.offsamples=0;r=mujoco.Renderer(m,width=640,height=360);sensor=mujoco.Renderer(m,width=320,height=240) if sensors else None
    measures=json.loads((out/'measurements.json').read_text());frames=[];sample_times=[]
    names=('robot_head','left_wrist','right_wrist');kind=report['case']['kind'];body=m.body('dish_returned_'+kind).id
    camera=mujoco.MjvCamera();camera.type=mujoco.mjtCamera.mjCAMERA_FREE;camera.distance=.65;camera.azimuth=145;camera.elevation=-25
    sensorfile=h5py.File(out/'robot_cameras.h5','w') if sensors else None
    try:
        with h5py.File(out/'trajectory.h5') as states:
            indices=list(range(0,len(states['time']),5));sensor_indices={i:j for j,i in enumerate(indices)}
            if sensorfile is not None:
                sensorfile['state_index']=indices;sensorfile['time']=states['time'][indices]
                sensorfile.attrs['clock']='Stored pre-action simulation time; three mounted views at 10 Hz'
                sensorfile.attrs['depth']='meters along positive optical Z';sensorfile.attrs['segmentation_channels']='MuJoCo object ID, MuJoCo object type'
                for name in names:
                    cid=m.camera(name).id;f=.5*240/np.tan(np.deg2rad(m.cam_fovy[cid])/2);group=sensorfile.create_group(name)
                    group['K']=[[f,0,159.5],[0,f,119.5],[0,0,1]]
                    for field,shape,dtype in [('rgb',(240,320,3),'u1'),('depth_m',(240,320),'f4'),('segmentation',(240,320,2),'i4'),('T_world_from_camera_optical',(4,4),'f8')]:
                        group.create_dataset(field,(len(indices),*shape),dtype=dtype,compression='gzip',compression_opts=2)
            for i in range(len(states['time'])):
                if i%4 and (sensorfile is None or i not in sensor_indices):continue
                d.time=float(states['time'][i])
                for key in ('qpos','qvel','mocap_pos','mocap_quat'):getattr(d,key)[:]=states[key][i]
                d.ctrl[:]=states['ctrl_before_command'][i];mujoco.mj_forward(m,d)
                if i%4==0:
                    r.update_scene(d,camera='front',scene_option=option);wide=r.render().copy()
                    camera.lookat[:]=.5*(d.xpos[body]+d.xpos[m.body('right_hand_C_MC').id]);r.update_scene(d,camera=camera,scene_option=option);close=r.render().copy()
                    frame=Image.fromarray(np.concatenate([wide,close],axis=1));draw=ImageDraw.Draw(frame)
                    draw.rectangle((0,0,1280,27),fill='#10232e');draw.text((10,8),f"H1-03 {kind} component | {d.time:.2f} s | {measures[i]['phase']} | physical contacts, no object attachment",fill='white')
                    frames.append(frame);sample_times.append(float(d.time))
                if sensorfile is not None and i in sensor_indices:
                    j=sensor_indices[i]
                    for name in names:
                        sensor.update_scene(d,camera=name,scene_option=option);sensorfile[name+'/rgb'][j]=sensor.render()
                        sensor.enable_depth_rendering();sensorfile[name+'/depth_m'][j]=sensor.render();sensor.disable_depth_rendering()
                        for gid,g in enumerate(sensor.scene.geoms[:sensor.scene.ngeom]):
                            if g.segid>=0:g.segid=gid
                        sensor.enable_segmentation_rendering();sensorfile[name+'/segmentation'][j]=sensor.render();sensor.disable_segmentation_rendering()
                        cid=m.camera(name).id;T=np.eye(4);T[:3,:3]=d.cam_xmat[cid].reshape(3,3)@np.diag([1,-1,-1]);T[:3,3]=d.cam_xpos[cid];sensorfile[name+'/T_world_from_camera_optical'][j]=T
                        if j==0:Image.fromarray(sensorfile[name+'/rgb'][j]).save(out/(name+'.png'))
                if i%100==0:print('Rendered',round(d.time,2),flush=True)
        durations=[round(1000*(b-a)) for a,b in zip(sample_times,sample_times[1:]+[report['duration_s']])]
        frames[0].save(out/'robot_action.webp',save_all=True,append_images=frames[1:],duration=durations,loop=0,quality=85,method=4)
        frames[len(frames)//2].save(out/'robot_action.jpg',quality=92)
    finally:
        r.close()
        if sensor is not None:sensor.close()
        if sensorfile is not None:sensorfile.close()
    manifest=dict(scope='verified_robot_component',full_task_success=False,human_review='pending',playback_rate=1.,preview_duration_ms=sum(durations),preview_times_s=sample_times,robot_camera_hz=10 if sensors else None,camera_streams=list(names) if sensors else [],state_hz=50,contact_hz=1000,artifacts={n:hashlib.sha256((out/n).read_bytes()).hexdigest() for n in ('scene.xml','trajectory.h5','actions.json','robot_action.webp')})
    (out/'review_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    title=f'H1-03: {kind} pickup'+(' and cart placement' if report['case'].get('place') else '')
    content=f'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>{title}</title><style>body{{font:17px/1.5 system-ui;background:#101a24;color:#e3ebee;max-width:1200px;margin:32px auto;padding:0 20px}}a{{color:#83d8ff}}img{{max-width:100%;border-radius:10px}}.scope{{background:#253746;padding:16px;border-radius:8px}}.grid{{display:grid;grid-template-columns:repeat(3,1fr);gap:12px}}@media(max-width:700px){{.grid{{grid-template-columns:1fr}}figure{{margin:12px 0}}}}</style><h1>{title}</h1><p class="scope"><b>Passed robot manipulation component; visual review pending.</b> This is not a completed H1-03 selective-clearing episode. The complete task still requires plate collection, a physical later human return, another collection batch, and final retreat.</p><img src="robot_action.webp" alt="Synchronized room and grasp views at simulation speed"><p>Blue returned {kind}: actuator-driven grasp with ordinary frictional contacts. The two diners continue their authored motions with attached incidental forks. No task object is attached.</p><p>Lift during retention: {report['hold_min_lift_m']*100:.1f} cm; peak finger force: {report['peak_finger_force_n']:.2f} N; robot–human/fixture contact events: {report['forbidden_contact_count']}. Fresh issued-command replay passed.</p><p><a href="report.json">Independent physical checks</a> · <a href="replay_report.json">Fresh replay</a> · <a href="execution.json">Declared reset and controller inputs</a> · <a href="trajectory.h5">50 Hz states</a> · <a href="actions.json">Issued commands</a> · <a href="physics_audit.jsonl.gz">1 kHz contact audit</a></p>'''
    if kind=='plate':content+='<p>Plate practice starts with the cup already staged on the cart. That reset is not evidence of cup transfer.</p>'
    if (out/'oracle.jsonl.gz').exists():content+='<p><a href="oracle.jsonl.gz">50 Hz live current-state planning oracle</a> · <a href="metadata.json">Names, units, geometry and camera metadata</a></p>'
    if sensors:
        content+='<h2>Synchronized robot sensors</h2><p>Head and both wrist cameras: 10 Hz RGB, metric depth, segmentation, per-frame extrinsics and intrinsics. Images below show the first frame; the HDF5 contains the sequence.</p><div class="grid">'+''.join(f'<figure><img src="{n}.png" alt="{n}"><figcaption>{n.replace("_"," ")}</figcaption></figure>' for n in names)+'</div><p><a href="robot_cameras.h5">Three-camera sequence</a> · <a href="render_metadata.json">Camera and segmentation ID map</a></p>'
    from hri_benchmark.scene import ROOT
    main_link=os.path.relpath(ROOT/'review.html',out);scene_link=os.path.relpath(ROOT/'evaluations/h103_scene/index.html',out)
    content+=f'<p><a href="{main_link}">Main review</a> · <a href="{scene_link}">Dining scene and asset provenance</a></p></html>'
    (out/'index.html').write_text(content);return manifest

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('episode');p.add_argument('--no-sensors',action='store_true');a=p.parse_args();export(a.episode,not a.no_sensors)
