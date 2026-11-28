"""Publish only passing context evidence, explicitly separate from robot success."""
import argparse,gzip,hashlib,html,json,re
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
from hri_benchmark.scene import ROOT


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def validated(out):
 reports={n:json.loads((out/n).read_text()) for n in ('dining_motion_report.json','dining_replay_report.json','anatomy_access_report.json')}
 for n,r in reports.items():
  if not r['passed'] or not all(r.get('checks',{}).values()):raise ValueError('Context checks failed: '+n)
  for f,digest in r['artifact_sha256'].items():
   if sha(out/f)!=digest:raise ValueError('Stale context evidence: '+f)
 return reports


def build(out):
 out=Path(out);reports=validated(out)
 animation=Image.open(out/'dining_motion.webp');size=animation.size
 writer=cv2.VideoWriter(str(out/'dining_motion.webm'),cv2.VideoWriter_fourcc(*'VP80'),12.5,size)
 if not writer.isOpened():raise RuntimeError('WebM encoder unavailable')
 duration=0
 for i in range(animation.n_frames):
  animation.seek(i);frame=animation.convert('RGB');duration+=animation.info.get('duration',80)
  writer.write(cv2.cvtColor(np.asarray(frame),cv2.COLOR_RGB2BGR))
 writer.release()
 cap=cv2.VideoCapture(str(out/'dining_motion.webm'));count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT));fps=cap.get(cv2.CAP_PROP_FPS);cap.release()
 if count!=animation.n_frames or abs(count/fps-reports['dining_motion_report.json']['duration_s'])>1e-6:raise ValueError('Preview clock mismatch')
 rows=json.loads((out/'access.json').read_text())
 # A metadata correction is a separate derived stream. Preserve runtime oracle
 # and all original source/report hashes; object states/contact records are unchanged.
 scene=json.loads((out/'shared_scene.json').read_text());center=scene['object_positions_m']['returned_plate'];region=dict(x=[center[0]-.11,center[0]+.11],y=[center[1]-.11,center[1]+.11],surface_z=.76)
 with gzip.open(out/'oracle.jsonl.gz','rt') as original,gzip.open(out/'oracle_scene_regions.jsonl.gz','wt') as corrected:
  for line in original:
   obs=json.loads(line);obs['task']['return_region']=region
   for name,item in obs['task']['objects'].items():
    p=obs['bodies'][item['body']]['position'];item['currently_in_return_region']=region['x'][0]<=p[0]<=region['x'][1] and region['y'][0]<=p[1]<=region['y'][1]
   corrected.write(json.dumps(obs,separators=(',',':'))+'\n')
 from hri_benchmark.h103_shared_workspace import SharedDiningEnv
 from hri_benchmark.observations import cameras
 import h5py,mujoco
 env=SharedDiningEnv(out/'scene.xml',scene)
 with h5py.File(out/'dining_states.h5') as states:
  for name in ('qpos','qvel','ctrl','mocap_pos','mocap_quat'):getattr(env.data,name)[:]=states[name][0]
  env.data.time=float(states['time'][0])
 mujoco.mj_forward(env.model,env.data)
 calibration=cameras(env.model,env.data,out/'robot_cameras',width=320,height=240,pointcloud=False)
 (out/'metadata.json').write_text(json.dumps(env.schema,indent=2)+'\n')
 for name in calibration:
  depth=np.load(out/'robot_cameras'/(name+'_depth_m.npy'))
  if depth.shape!=(240,320) or not np.isfinite(depth).all() or not (depth>0).all():raise ValueError('Invalid camera depth')
 samples=[dict(t=r['time_s'],plates={n:dict(occupied=p['access']['occupied'],allowed=p['gate']['allowed'],clear_duration_s=p['gate']['clear_duration_s'],blockers=sorted({b['body'] for b in p['access']['blockers']})) for n,p in r['plates'].items()}) for r in rows]
 (out/'review_access.json').write_text(json.dumps(samples,separators=(',',':')))
 report=dict(scope='Human motion and access-gate context; no robot plate pickup',full_task_success=False,human_review='pending',playback_rate=1.,frames=count,fps=fps,duration_s=count/fps,oracle_correction='Derived oracle_scene_regions.jsonl.gz replaces the inherited service-mat annotation with the declared near-diner blue-plate return zone. Raw runtime oracle and source snapshot retained; poses, contacts and controls unchanged.',postprocessor_sha256=sha(Path(__file__)),artifacts={n:sha(out/n) for n in ('dining_motion.webm','dining_motion.webp','dining_00s.jpg','review_access.json','oracle_scene_regions.jsonl.gz','dining_motion_report.json','dining_replay_report.json','anatomy_access_report.json')})
 report['camera_scope']='One synchronized initial RGB-D/segmentation sample per head and wrist camera; no camera sequence export for this context run.'
 report['artifacts'].update({str(p.relative_to(out)):sha(p) for p in [out/'metadata.json',*sorted((out/'robot_cameras').glob('*'))]})
 (out/'review_manifest.json').write_text(json.dumps(report,indent=2)+'\n')
 intervals=reports['anatomy_access_report.json']['gate']['returned_plate']['permitted_intervals_s']
 interval_text=', '.join(f'{a:.2f}–{b:.2f} s' for a,b in intervals)
 page='''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>H1-03 · active left arms and plate access</title><style>body{font:17px/1.55 system-ui;background:#f5f3ee;color:#172f32;max-width:1120px;margin:28px auto;padding:0 18px}a{color:#135b73}video{width:100%;border-radius:10px;background:#142e31}.notice{background:#fff0c8;padding:14px;border-radius:8px}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:14px}.card{background:white;padding:14px;border-radius:8px}button{font:inherit;padding:8px;margin:5px 5px 5px 0}code{overflow-wrap:anywhere}summary{cursor:pointer;margin:20px 0}h1{line-height:1.2}li{margin:8px 0}</style><h1>Active left arms and shared plate space</h1><p class="notice"><strong>Scene and coordination diagnostic.</strong> Both diners now move their left hands between the plate area and nearby napkins. This recording validates human motion and the observed access signal. The robot does not pick up plates in this clip.</p><video id="motion" controls playsinline preload="metadata" poster="dining_00s.jpg" src="dining_motion.webm"></video><p>Left view: room and robot. Right view: diners and dishes. Both show the same recorded state at normal simulation speed.</p><div><button data-seek="0">Arms occupy plate space</button><button data-seek="8.5">Hands moved away</button><button data-seek="16.8">Arms return</button></div><p id="clock">Frame time: 0.00 s</p><div class="grid"><div class="card"><b>Blue plate · designated returned</b><p id="blue"></p></div><div class="card"><b>Purple plate · still with its guest</b><p id="purple"></p></div></div>'''
 page+=f'<p>Blue-plate spatial permission windows: <b>{interval_text}</b>. Entry needs 0.30 s of uninterrupted observed clearance. Returning hands or forearms revoke the signal.</p>'
 page+='''<p>Left-hand motion is authored within calibrated shoulder, elbow, forearm and wrist bounds. Both hands and forearms count as obstacles. The robot’s unused left arm starts lower beside its body; a proposed reaching path failed collision screening and is excluded.</p><details><summary>What is checked and what remains</summary><p>The motion/contact audit, independent reconstruction of both arms, and fresh control replay must pass before this page is generated. Task dishes remain free bodies; there are no sticky fingertips or task-object attachments. Incidental human forks remain attached for animation, as authorized.</p><p>Access uses conservative collision-mesh bounds around a candidate approach volume. It does not prove a particular robot path is collision-free. The purple plate still needs a physical human return. A verified plate grasp, robot approach/recovery and full clearing episode remain incomplete.</p><p>Visual acceptance is pending. Bodies/clothing use <a href="https://github.com/makehumancommunity/makehuman">MakeHuman</a>; the photo-based room and materials are described in the <a href="../h103_scene/index.html">original context/provenance page</a>.</p></details><details><summary>Three robot-camera samples</summary><p>Head and both wrist RGB-D/segmentation cameras share the recorded initial state. These are single samples; full camera sequences are not exported for this context diagnostic.</p><div class="grid"><figure><img style="width:100%" src="robot_cameras/robot_head_rgb.png" alt="Robot head camera"><figcaption>Head</figcaption></figure><figure><img style="width:100%" src="robot_cameras/left_wrist_rgb.png" alt="Robot left wrist camera"><figcaption>Left wrist · lowered posture</figcaption></figure><figure><img style="width:100%" src="robot_cameras/right_wrist_rgb.png" alt="Robot right wrist camera"><figcaption>Right wrist</figcaption></figure></div><p><a href="robot_cameras/calibration.json">Camera calibration</a> · <a href="metadata.json">Body, mesh, segmentation and camera metadata</a></p></details><details><summary>Evidence and current-state planning data</summary><ul><li><a href="dining_motion_report.json">Motion, furniture and 1 kHz contact checks</a></li><li><a href="anatomy_access_report.json">Independent anatomy and plate-access audit</a></li><li><a href="dining_replay_report.json">Fresh simulator replay</a></li><li><a href="dining_states.h5">50 Hz states</a> · <a href="dining_contacts.jsonl.gz">1 kHz contact log</a></li><li><a href="oracle_scene_regions.jsonl.gz">Current-state oracle with this scene’s return zone</a> · <a href="access.json">Full observed access/gate stream</a></li><li><a href="shared_scene.json">Scene configuration</a> · <a href="source_sha256.json">Recorded source hashes</a> · <a href="review_manifest.json">Preview and metadata provenance</a></li></ul><p>The raw runtime oracle is retained. The derived oracle corrects its inherited service-mat annotation to this scene’s near-diner return zone; physical state and contact data are unchanged.</p></details><p><a href="../../review.html#h103-shared">Back to review</a></p><script>
const video=document.getElementById('motion');let rows=[];
function show(){if(!rows.length)return;const frame=Math.min(Math.floor((video.currentTime+1e-7)*12.5),224);const r=rows[frame*4];document.getElementById('clock').textContent='Frame time: '+r.t.toFixed(2)+' s';const b=r.plates.returned_plate,p=r.plates.later_plate;document.getElementById('blue').textContent=b.occupied?'Occupied — wait outside the approach space.':b.allowed?'Spatial clearance confirmed. A verified approach/grasp is still required.':'Space clear — confirming continuous clearance.';document.getElementById('purple').textContent=(p.occupied?'Occupied. ':'Space clear. ')+'Do not collect: this plate has not been returned.';}
if(location.protocol!=='file:'){fetch(video.getAttribute('src')).then(r=>r.blob()).then(blob=>{const url=URL.createObjectURL(blob);video.src=url;video.load();window.addEventListener('pagehide',()=>URL.revokeObjectURL(url),{once:true});}).catch(()=>{});}show();video.addEventListener('timeupdate',show);video.addEventListener('seeked',show);document.querySelectorAll('[data-seek]').forEach(b=>b.onclick=()=>{video.pause();video.currentTime=Number(b.dataset.seek)});
</script></html>'''
 page=page.replace('),224);',f'),{count-1});')
 display_rows=[dict(t=r['t'],plates={n:dict(occupied=p['occupied'],allowed=p['allowed']) for n,p in r['plates'].items()}) for r in samples]
 page=page.replace('let rows=[];', 'const rows='+json.dumps(display_rows,separators=(',',':'))+';')
 (out/'index.html').write_text(page)
 report['artifacts']['index.html']=sha(out/'index.html')
 (out/'review_manifest.json').write_text(json.dumps(report,indent=2)+'\n')
 return report


def update(root=ROOT):
 selection=root/'configs/h103_shared_review.json'
 if not selection.exists():return False
 out=root/json.loads(selection.read_text())['episode'];validated(out)
 manifest=json.loads((out/'review_manifest.json').read_text())
 for n,digest in manifest['artifacts'].items():
  if sha(out/n)!=digest:raise ValueError('Stale shared-scene preview: '+n)
 rel=out.relative_to(root).as_posix()
 block=f'''<!-- H103 SHARED START --><section id="h103-shared"><details><summary>Earlier dining-motion diagnostic — before the bimanual robot layout</summary><div class="eyebrow">H1-03 · New scene and access diagnostic</div><h2>Both diners use their left arms</h2><span class="status partial">Human motion and plate-access signal · no plate pickup shown</span><p>Blue and purple plates now lie beneath the diners’ reach paths. Their left hands move between the plate area and nearby napkins while their right hands hold forks. The robot’s unused left arm rests lower beside its body.</p><video controls playsinline preload="metadata" poster="{rel}/dining_00s.jpg" src="{rel}/dining_motion.webm" style="width:100%;border-radius:10px" aria-label="18-second shared-workspace dining context"></video><p>18 seconds · synchronized room/diner views · original simulation speed · visual review pending.</p><p><a href="{rel}/index.html"><b>Open plate-access review with synchronized occupied/clear labels</b></a></p><p>Human motion, contact and fresh replay checks passed. Spatial access requires continuous measured clearance and is revoked when arms return. A physical robot plate pickup and full H1-03 episode are still pending.</p></details></section><script>(()=>{{const v=document.querySelector('#h103-shared video');if(location.protocol!=='file:')fetch(v.getAttribute('src')).then(r=>r.blob()).then(b=>{{const u=URL.createObjectURL(b);v.src=u;v.load();window.addEventListener('pagehide',()=>URL.revokeObjectURL(u),{{once:true}});}}).catch(()=>{{}});v.addEventListener('play',()=>{{document.querySelectorAll('.playback .play[aria-pressed="true"]').forEach(b=>b.click());document.querySelectorAll('video').forEach(o=>{{if(o!==v)o.pause()}})}});document.addEventListener('click',e=>{{if(e.target.closest('.playback .play'))v.pause()}})}})();</script><!-- H103 SHARED END -->'''
 path=root/'review.html';page=path.read_text();page=re.sub(r'<!-- H103 SHARED START -->.*?<!-- H103 SHARED END -->','',page,flags=re.S)
 anchor='<!-- H103 COMPONENT END -->';page=page.replace(anchor,anchor+block,1)
 page=re.sub(r'<a href="#h103-shared">.*?</a>','',page)
 page=page.replace('<a href="#h103-cup">','<a href="#h103-shared">Earlier dining motion</a><a href="#h103-cup">',1)
 # Avoid duplicate nav entries on repeated insertion.
 page=page.replace('<a href="#h103-shared">Earlier dining motion</a>'*2,'<a href="#h103-shared">Earlier dining motion</a>')
 path.write_text(page);return True

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('out',type=Path,nargs='?');p.add_argument('--update-main',action='store_true');a=p.parse_args()
 if a.out:print(json.dumps(build(a.out),indent=2))
 if a.update_main:print('Main review updated:',update())
