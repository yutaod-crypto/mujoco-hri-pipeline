"""Render the photo-guided H1-03 scene; no task-success claim."""
import argparse,hashlib,html,json
from pathlib import Path
import mujoco,numpy as np
from PIL import Image
from hri_benchmark.dining_scene import build_scene,OBJECTS
from hri_benchmark.dining_env import DiningEnv
from hri_benchmark.observations import cameras
from hri_benchmark.scene import ROOT

def run(out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    motion=json.loads((out/'dining_motion_report.json').read_text()) if (out/'dining_motion_report.json').exists() else None
    mode=motion.get('utensil_mode','free_contact') if motion else 'attached_context'
    candidate=out/'scene_candidate.xml'
    human=build_scene(candidate,utensil_mode=mode)
    if motion and hashlib.sha256(candidate.read_bytes()).hexdigest()!=motion['artifact_sha256']['scene.xml']:
        raise RuntimeError('Scene changed since motion recording; record and replay before rebuilding review')
    candidate.replace(out/'scene.xml')
    env=DiningEnv(out/'scene.xml',human=human,ready_reset=False)
    m,d=env.model,env.data
    obs=env.observe()
    (out/'metadata.json').write_text(json.dumps(env.schema,indent=2))
    (out/'initial_oracle.json').write_text(json.dumps(obs))
    np.savez_compressed(out/'initial_state.npz',qpos=d.qpos,qvel=d.qvel,ctrl=d.ctrl,mocap_pos=d.mocap_pos,mocap_quat=d.mocap_quat,time=d.time)
    reference=json.loads((ROOT/'configs/scenes/h1_03_reference.json').read_text())
    (out/'reference.json').write_text(json.dumps(reference,indent=2))
    option=mujoco.MjvOption();option.geomgroup[3:5]=0;option.sitegroup[:]=0
    renderer=mujoco.Renderer(m,width=1200,height=720)
    for name in ('front','diners','hand_closeup','top'):
        renderer.update_scene(d,camera=name,scene_option=option)
        Image.fromarray(renderer.render().copy()).save(out/(name+'.png'))
    for i in range(2):
        camera=mujoco.MjvCamera();camera.type=mujoco.mjtCamera.mjCAMERA_FREE
        camera.lookat[:]=d.geom_xpos[m.geom(f'utensil_guest{i+1}_handle').id]
        camera.distance=.32;camera.azimuth=70+180*i;camera.elevation=-20
        renderer.update_scene(d,camera=camera,scene_option=option)
        Image.fromarray(renderer.render().copy()).save(out/f'guest{i+1}_grip.png')
    renderer.close()
    cameras(m,d,out/'robot_cameras',pointcloud=True)
    source_files=['scripts/h103_screen_dining.py','scripts/h103_plan_dining.py','src/hri_benchmark/workcell_env.py','src/hri_benchmark/observations.py','src/hri_benchmark/contact_metrics.py','src/hri_benchmark/hand_control.py','src/hri_benchmark/fork.py','src/hri_benchmark/human.py','src/hri_benchmark/human_arm.py','src/hri_benchmark/human_appearance.py','src/hri_benchmark/dining_utensils.py','src/hri_benchmark/dynamic_dining_hands.py','scripts/h103_dining_motion.py','configs/dining_grips/male.json','configs/dining_grips/female.json','configs/dining_grips/male_motion.json','configs/dining_grips/female_motion.json','assets/vendor/makehuman_appearance/body_manifest.json','assets/vendor/makehuman_appearance/system_assets/manifest.json','assets/vendor/polyhaven/manifest.json','src/hri_benchmark/dining_scene.py','src/hri_benchmark/dining_env.py','tasks/h1_03_table_clearing.json','src/hri_benchmark/dining_appearance.py','scripts/h103_scene_preview.py','configs/scenes/h1_03_reference.json']
    hashes={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in source_files}
    for name in source_files:
        dest=out/'source'/name;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes((ROOT/name).read_bytes())
    report=dict(task_id='H1-03',status='scene_preview_only',full_task_success=False,utensil_mode=mode,cart_collection_executed=False,human_review='pending',reference_pixels_archived=False,dimensions_estimated=True,model_compiles=True,free_object_count=sum(m.joint('dish_'+n+'_free').type==mujoco.mjtJoint.mjJNT_FREE for n in OBJECTS).item(),robot_cameras=[n for n in ('robot_head','left_wrist','right_wrist') if m.camera(n).id>=0],source_sha256=hashes,model_sha256=hashlib.sha256((out/'scene.xml').read_bytes()).hexdigest(),limitations=['No complete selective-clearing controller or verified execution yet.','This scene preview does not execute the separately verified cup/plate controllers.','Two scripted MakeHuman actors; human-tool model: '+mode+'. No ingestion or food pickup physics.','This is a visual approximation from one photo, not a metric reconstruction.','Camera files are one initial-state sample, not an episode dataset.'])
    (out/'report.json').write_text(json.dumps(report,indent=2))
    motion=json.loads((out/'dining_motion_report.json').read_text()) if (out/'dining_motion_report.json').exists() else None
    if motion:
        report['dining_context_report']='dining_motion_report.json';report['dining_context_checks_passed']=motion['passed']
        (out/'report.json').write_text(json.dumps(report,indent=2))
    page='''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>H1-03 · two diners</title><style>body{font:17px/1.5 system-ui;background:#f5f3ee;color:#172f32;max-width:1200px;margin:32px auto;padding:0 20px}img{width:100%;border-radius:8px;background:#ddd}h1{margin-bottom:6px}a{color:#135b73}.status{background:#fff0c8;padding:14px;border-radius:8px}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:18px}figcaption{font-size:15px}figure{margin:16px 0}li{margin:6px 0}button{padding:9px 16px;font:inherit;border:1px solid #54747b;border-radius:6px;background:white;cursor:pointer}summary{cursor:pointer;font-weight:600;margin:20px 0}code{overflow-wrap:anywhere}</style><h1>H1-03: two guests dining, robot at the side</h1><p class="status"><strong>Dining context preview.</strong> This page shows the room, clothed actors and utensil-holding motions. A complete robot table-clearing task has not been verified. Visual acceptance is pending.</p>'''
    if motion:
        failed=[k for k,v in motion['checks'].items() if not v]
        page+=f'<h2>Dining motion · {motion["duration_s"]:.0f} seconds</h2><p>A male and a female guest face each other. Each moves a fork toward the plate and mouth, then lowers it. Their motions are staggered. The robot holds its posture.</p>'
        page+='<p><strong>Cart status: empty.</strong> The stationary wheeled clearing cart is beside the robot. No plates have been collected or placed in it in this recording.</p>'
        page+='''<figure><img id="motion" src="dining_00s.jpg" alt="Two synchronized views of the same dining motion"><figcaption>Left: room and robot context. Right: diner and utensil view. Both panels use the same simulation state and clock; playback runs at simulation speed.</figcaption></figure><button id="play">Play dining motion</button><script>let playing=false;document.getElementById('play').onclick=()=>{playing=!playing;document.getElementById('motion').src=playing?'dining_motion.webp?t='+Date.now():'dining_00s.jpg';document.getElementById('play').textContent=playing?'Stop':'Play dining motion';};</script>'''
        page+='<p><strong>Motion checks:</strong> '+('passed the recorded local checks.' if not failed else 'needs further work: '+html.escape(', '.join(failed))+'.')+' <a href="dining_motion_report.json">Motion, contact and clearance report</a>.</p>'
        if mode=='attached_context':
            page+='<p><strong>Human props: attached for animation.</strong> Each incidental fork is fixed to the wrist with fingers posed around its handle. Collision geometry stays active, and prop contacts are logged. This does not test physical grasp retention. Seven task dishes remain free physical bodies; they cannot use this attachment shortcut.</p>'
        else:
            page+='<p><strong>Human props: physical contact mode.</strong> Free forks are held by servo-tracked dynamic fingers with normal friction. Grasp retention, axis drift, tip error and full-arm clearance are checked separately.</p>'
        page+='<p>Forks are already held at reset. Utensil pickup, food acquisition and ingestion are not demonstrated. The actors remain scripted; fixed-object overlaps are screened geometrically.</p>'
    page+='''<details><summary>Human utensil grip poses</summary><p>Close views of the fitted finger poses at reset. The default forks are incidental wrist attachments; these images do not establish a physical grasp.</p><div class="grid"><figure><img src="guest1_grip.png" alt="Male guest fingers around the fork handle"><figcaption>Guest 1 · male body and fitted grip.</figcaption></figure><figure><img src="guest2_grip.png" alt="Female guest fingers around the fork handle"><figcaption>Guest 2 · female body and fitted grip.</figcaption></figure></div></details>'''
    page+='''<details><summary>Room layout and task objects</summary><figure><img src="front.png" alt="Two clothed MakeHuman guests facing across a wood table with the G1 at the side"><figcaption>Photo-guided room: curved wood pedestal table, slatted chairs, teal walls, divided window, rug and navy vases. Photographed wood and woven fabric materials add surface detail. The red cushions are a style adaptation.</figcaption></figure><div class="grid"><figure><img src="hand_closeup.png" alt="Returned and active dishes"><figcaption>Blue cup and plate: returned items for the robot. Purple plate: a later return. Orange and ochre tableware: protected items belonging to the diners.</figcaption></figure><figure><img src="top.png" alt="Task layout from above"><figcaption>Top view of the two place settings, service area and clearing cart. Seven free tableware bodies and two incidental dining forks. The cart is empty.</figcaption></figure></div></details><details><summary>Human assets, motion sources and contact model</summary><p>Bodies use the open-source <a href="https://github.com/makehumancommunity/makehuman">MakeHuman</a> base mesh, rig and male/female morph targets. The <a href="https://static.makehumancommunity.org/assets/assetpacks/makehuman_system_assets.html">CC0 MakeHuman system asset pack</a> provides real shirt/trouser meshes, shoes, hair and eyes. Clothing is skinned to the rig; it is not deformable cloth simulation.</p><p>Body and clothing collision envelopes use per-bone convex mesh hulls. Contact records identify the guest, body region, force (N), impulse (N s), closing speed and penetration. They approximate the surface and do not model tissue pressure or injury.</p><p>Dining action phases were informed by <a href="https://homepages.inf.ed.ac.uk/rbf/EATSENSE/">EatSense</a> and <a href="https://pmc.ncbi.nlm.nih.gov/articles/PMC8553040/">measured eating kinematics</a>. These are locally authored, bounded trajectories, not motion-capture retargeting. <a href="https://robocasa.ai/assets/robocasa_rss24.pdf">RoboCasa</a> informed the reference-based layout, asset and material workflow; rendering here remains native MuJoCo.</p><p><a href="source/assets/vendor/makehuman_appearance/body_manifest.json">Body sources and hashes</a> · <a href="source/assets/vendor/makehuman_appearance/system_assets/manifest.json">Clothing sources and hashes</a> · <a href="source/assets/vendor/polyhaven/manifest.json">Material sources and licenses</a></p></details><details><summary>Three mounted robot cameras and planning data</summary><p>Head, left wrist and right wrist RGB-D/segmentation samples share the initial simulator state. Full motion states and 1 kHz contacts are available separately; these camera images are static samples.</p><div class="grid">'''
    for name,label in [('robot_head','Head camera'),('left_wrist','Left wrist camera'),('right_wrist','Right wrist camera')]:page+=f'<figure><img src="robot_cameras/{name}_rgb.png" alt="{label}"><figcaption>{label}</figcaption></figure>'
    page+='''</div><p><a href="initial_oracle.json">Current-state planning oracle</a> · <a href="metadata.json">Geometry, body and camera metadata</a> · <a href="robot_cameras/calibration.json">Camera calibration</a> · <a href="dining_states.h5">50 Hz motion states</a> · <a href="dining_contacts.jsonl.gz">1 kHz contacts</a> · <a href="dining_motion_metrics.npz">Arm and grip measurements</a> · <a href="dining_replay_report.json">Fresh control replay</a></p></details><p><a href="reference.json">Photo reference and adaptations</a> · <a href="report.json">Scene report</a> · <a href="../../review.html">Verified fork handover examples</a></p></html>'''
    (out/'index.html').write_text(page)
    print(json.dumps(dict(path=str(out/'index.html'),report=report),indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',default=str(ROOT/'evaluations/h103_scene'));run(p.parse_args().out)
