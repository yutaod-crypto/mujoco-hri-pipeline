"""One-clock video and three-camera ground truth for a passing replayed component."""
import argparse,hashlib,json,os
from pathlib import Path
import cv2,h5py,mujoco,numpy as np
from PIL import Image,ImageDraw

LABELS=dict(wait_clear='Wait for the diner to clear the pickup',left_lower='Left approach',left_insert='Left rim insertion',left_close='Left grip',left_lift='Left pickup',left_carry='Move to receiving pose',right_insert='Right approach',right_close='Confirm right-hand support',left_release='Release left grip',left_clear='Withdraw left hand',left_park='Move left arm clear',turn_to_cart='Turn toward cart',right_carry='Carry to cart',right_lower_cart='Lower onto cart',right_release='Release plate',right_clear='Withdraw right hand',done='Component completed')

def export(episode,sensors=True):
 out=Path(episode).resolve();report=json.loads((out/'report.json').read_text());replay=json.loads((out/'replay_report.json').read_text())
 if not report['component_passed'] or not replay['passed']:raise ValueError('Passing physical checks and fresh replay required')
 harder=bool(report.get('coordination',{}).get('swept_gate_enabled'));coordination=None
 if harder:
  for name in ('coordination_audit.json','dining_motion_report.json'):
   evidence=json.loads((out/name).read_text())
   if not evidence['passed'] or not all(evidence['checks'].values()):raise ValueError('Independent audit rejected: '+name)
   if name=='dining_motion_report.json' and evidence.get('pose_source')!='recorded physics execution':raise ValueError('Recorded motion evidence required')
   for filename,digest in evidence['artifact_sha256'].items():
    if hashlib.sha256((out/filename).read_bytes()).hexdigest()!=digest:raise ValueError('Changed independent evidence: '+filename)
   if name=='coordination_audit.json':coordination=evidence
 for name,digest in report['artifact_sha256'].items():
  if digest!=replay['artifact_sha256'][name] or hashlib.sha256((out/name).read_bytes()).hexdigest()!=digest:raise ValueError('Changed evidence: '+name)
 from hri_benchmark.dining_food import FoodPresentation
 m=mujoco.MjModel.from_xml_path(str(out/'scene.xml'));d=mujoco.MjData(m);m.vis.quality.offsamples=0;op=mujoco.MjvOption();op.geomgroup[3:5]=0;op.sitegroup[:]=0
 food=FoodPresentation(m)
 r=mujoco.Renderer(m,width=640,height=360);sensor=mujoco.Renderer(m,width=320,height=240) if sensors else None;names=('robot_head','left_wrist','right_wrist');body=m.body('dish_returned_plate').id
 wide=mujoco.MjvCamera();wide.type=mujoco.mjtCamera.mjCAMERA_FREE;wide.lookat[:]=[.66,.04,.82];wide.distance=3.;wide.azimuth=135;wide.elevation=-24
 close=mujoco.MjvCamera();close.type=mujoco.mjtCamera.mjCAMERA_FREE;close.distance=.68;close.azimuth=0;close.elevation=-30
 measures=json.loads((out/'measurements.json').read_text());video=cv2.VideoWriter(str(out/'plate_action.webm'),cv2.VideoWriter_fourcc(*'VP80'),12.5,(1280,360));frames=0;times=[];poster=None
 if not video.isOpened():raise RuntimeError('Video encoder unavailable')
 sf=h5py.File(out/'robot_cameras.h5','w') if sensors else None
 try:
  with h5py.File(out/'trajectory.h5') as f:
   indices=list(range(0,len(f['time']),5));smap={i:j for j,i in enumerate(indices)}
   if sf is not None:
    sf['state_index']=indices;sf['time']=f['time'][indices];sf.attrs['clock']='50 Hz pre-action state clock sampled at 10 Hz';sf.attrs['depth']='optical Z in meters';sf.attrs['segmentation']='MuJoCo object ID and object type'
    for name in names:
     cid=m.camera(name).id;focal=.5*240/np.tan(np.deg2rad(m.cam_fovy[cid])/2);g=sf.create_group(name);g['K']=[[focal,0,159.5],[0,focal,119.5],[0,0,1]]
     for field,shape,dtype in [('rgb',(240,320,3),'u1'),('depth_m',(240,320),'f4'),('segmentation',(240,320,2),'i4'),('T_world_from_camera_optical',(4,4),'f8')]:g.create_dataset(field,(len(indices),*shape),dtype=dtype,compression='gzip',compression_opts=2)
   for i in range(len(f['time'])):
    if i%4 and (sf is None or i not in smap):continue
    d.time=float(f['time'][i])
    for k in ('qpos','qvel','mocap_pos','mocap_quat'):getattr(d,k)[:]=f[k][i]
    d.ctrl[:]=f['ctrl_before_command'][i];mujoco.mj_forward(m,d);food.apply(d)
    if i%4==0:
     phase=measures[i]['phase'];close.azimuth=180 if phase in ('turn_to_cart','right_carry','right_lower_cart','right_release','right_clear','done') else (270 if phase in ('left_carry','right_insert','right_close','left_release','left_clear','left_park') else 0)
     r.update_scene(d,camera='front',scene_option=op);room=r.render().copy();close.lookat[:]=d.xpos[body]+[0,0,.015];r.update_scene(d,camera=close,scene_option=op);detail=r.render().copy();frame=Image.fromarray(np.concatenate([room,detail],axis=1));draw=ImageDraw.Draw(frame);draw.rectangle((0,0,1280,27),fill='#10232e');draw.text((10,8),f"H1-03 plate component | {d.time:05.2f} s | {LABELS.get(measures[i]['phase'],measures[i]['phase'])}",fill='white')
     if harder and phase=='wait_clear':
      text='Human / utensil blocks proposed approach: robot holding' if measures[i]['pickup_access']['occupied'] else 'Observed path clear: confirming 0.30 s continuous clearance'
      draw.rectangle((0,27,1280,48),fill='#744a16' if measures[i]['pickup_access']['occupied'] else '#245d51');draw.text((10,32),text,fill='white')
     video.write(cv2.cvtColor(np.asarray(frame),cv2.COLOR_RGB2BGR));frames+=1;times.append(float(d.time))
     if measures[i]['phase'] in ('left_lift','right_carry','done'):poster=frame.copy()
    if sf is not None and i in smap:
     j=smap[i]
     for name in names:
      sensor.update_scene(d,camera=name,scene_option=op);sf[name+'/rgb'][j]=sensor.render();sensor.enable_depth_rendering();sf[name+'/depth_m'][j]=sensor.render();sensor.disable_depth_rendering()
      for gid,g in enumerate(sensor.scene.geoms[:sensor.scene.ngeom]):
       if g.segid>=0:g.segid=gid
      sensor.enable_segmentation_rendering();sf[name+'/segmentation'][j]=sensor.render();sensor.disable_segmentation_rendering();cid=m.camera(name).id;T=np.eye(4);T[:3,:3]=d.cam_xmat[cid].reshape(3,3)@np.diag([1,-1,-1]);T[:3,3]=d.cam_xpos[cid];sf[name+'/T_world_from_camera_optical'][j]=T
      if j==0:Image.fromarray(sf[name+'/rgb'][j]).save(out/f'{name}.png')
    if i%200==0:print('Rendered',round(d.time,2),flush=True)
  if poster is None:raise ValueError('No successful endpoint frame')
  poster.save(out/'plate_action.jpg',quality=92)
 finally:
  video.release();r.close()
  if sensor is not None:sensor.close()
  if sf is not None:sf.close()
 from hri_benchmark.observations import metadata
 render_meta=metadata(m);render_meta['presentation']=food.metadata()
 (out/'render_metadata.json').write_text(json.dumps(render_meta,indent=2))
 (out/'presentation.json').write_text(json.dumps(dict(**food.metadata(),source_sha256=hashlib.sha256(Path(__import__('hri_benchmark.dining_food',fromlist=['__file__']).__file__).read_bytes()).hexdigest()),indent=2))
 manifest=dict(scope='verified_bimanual_plate_component' if report['scope']=='transfer' else 'verified_left_plate_pickup_only',full_task_success=False,human_review='pending',video_fps=12.5,video_frames=frames,video_frame_times_s=times,simulation_duration_s=report['duration_s'],video_duration_s=frames/12.5,final_frame_padding_s=frames/12.5-report['duration_s'],external_detail_camera=dict(pickup_azimuth_deg=0,handoff_azimuth_deg=270,cart_azimuth_deg=180,elevation_deg=-30,phase_changes_are_camera_cuts=True),robot_camera_hz=10 if sensors else None,camera_streams=list(names) if sensors else [],state_hz=50,contact_hz=1000,artifact_sha256={n:hashlib.sha256((out/n).read_bytes()).hexdigest() for n in ('scene.xml','trajectory.h5','actions.json','measurements.json','events.json','plate_action.webm','render_metadata.json','presentation.json',*(['robot_cameras.h5'] if sensors else []))})
 (out/'review_manifest.json').write_text(json.dumps(manifest,indent=2));title=('Wait for the diner → left pickup → right takeover → cart' if harder else 'Left pickup → right takeover → cart') if report['scope']=='transfer' else 'Successful left-hand plate pickup'
 scope='Complete one-plate transfer component.' if report['scope']=='transfer' else 'Pickup and retained lift only; this recording does not show right-hand takeover or cart placement.'
 facts=f"Duration {report['duration_s']:.2f} s · peak summed plate-contact load on one hand {report['maxima']['force_n']:.2f} N · forbidden contact events {len(report['forbidden_contacts'])} · fresh control replay passed."
 page=f'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{title}</title><style>body{{font:17px/1.5 system-ui;max-width:1200px;margin:32px auto;padding:0 20px;color:#19323b;background:#f4f2ed}}video,img{{width:100%;border-radius:10px}}a{{color:#12617b}}.scope{{background:#e3f0ea;padding:16px;border-radius:8px}}.cameras{{display:grid;grid-template-columns:repeat(3,1fr);gap:12px}}figure{{margin:0}}@media(max-width:700px){{.cameras{{grid-template-columns:1fr}}}}</style><h1>{title}</h1><p class="scope"><b>{scope}</b> Physical checks and fresh control replay pass; visual review is pending. Full H1-03 still needs cup collection and the later plate batch.</p><video controls preload="metadata" poster="plate_action.jpg"><source src="plate_action.webm" type="video/webm"></video><p>{facts}</p><p>The blue plate is a free body with unchanged mass and contact materials. No sticky fingertips, task-object attachments, added object forces or object-pose overrides are used. The cup starts on the stationary cart for this plate component.</p><p>The clothed male and female diners use MakeHuman CC0 meshes and calibrated scripted dining motions. Their collision surfaces are kinematic. Incidental forks are attached to their hands under the previously authorized context-prop exception.</p><p><a href="report.json">Physical checks</a> · <a href="replay_report.json">Fresh replay</a> · <a href="events.json">Phase timestamps</a> · <a href="trajectory.h5">50 Hz states</a> · <a href="actions.json">Issued controls</a> · <a href="oracle.jsonl.gz">Current-state planning oracle</a> · <a href="physics_audit.jsonl.gz">1 kHz contact forces</a> · <a href="execution.json">Reset and controller declaration</a></p>'''
 if food.bindings:page+='<p>Food decoration is centered in the measured plate frame during rendering. <a href="presentation.json">Presentation correction</a>; the original physics record is unchanged.</p>'
 if harder:
  page+=f'<p><b>Observed wait: {coordination["actual_entry_s"]:.2f} seconds.</b> The proposed approach is initially blocked by the human forearm. Entry requires 0.30 seconds of observed continuous clearance. The full wait is shown at simulation speed.</p><p><a href="coordination_audit.json">Independent clearance and load-transfer audit</a> · <a href="dining_motion_report.json">Recorded human-arm checks</a></p>'
 if sensors:page+='<h2>Robot camera data</h2><p>Head and both wrists, synchronized at 10 Hz: RGB, metric depth, segmentation, intrinsics and per-frame extrinsics. Images below are the initial frame.</p><div class="cameras">'+''.join(f'<figure><img src="{n}.png" alt="{n}"><figcaption>{n.replace("_"," ")}</figcaption></figure>'for n in names)+'</div><p><a href="robot_cameras.h5">Three-camera ground truth</a> · <a href="render_metadata.json">Camera and segmentation IDs</a></p>'
 page+="<script>(()=>{const s=document.querySelector('#h103-bimanual')||document;const v=s.querySelector('video');if(!v)return;const buttons=[...s.querySelectorAll('button')];if(location.protocol!=='file:'){buttons.forEach(b=>b.disabled=true);fetch(v.querySelector('source').src).then(r=>{if(!r.ok)throw Error('Video fetch failed');return r.blob()}).then(blob=>{const url=URL.createObjectURL(blob);v.addEventListener('loadedmetadata',()=>buttons.forEach(b=>b.disabled=false),{once:true});v.src=url;v.load();window.addEventListener('pagehide',()=>URL.revokeObjectURL(url),{once:true})}).catch(()=>buttons.forEach(b=>b.disabled=false))}v.addEventListener('play',()=>document.querySelectorAll('video').forEach(other=>{if(other!==v)other.pause()}))})();</script>"
 root=Path(__file__).resolve().parents[1];page+=f'<p><a href="{os.path.relpath(root/"review.html",out)}#h103-bimanual">Main review</a> · <a href="{os.path.relpath(root/"docs/human_motion.md",out)}">Human model and motion provenance</a></p></html>';(out/'index.html').write_text(page);return manifest

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('episode');p.add_argument('--no-sensors',action='store_true');a=p.parse_args();export(a.episode,not a.no_sensors)
