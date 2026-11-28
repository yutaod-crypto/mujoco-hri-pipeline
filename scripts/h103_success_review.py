"""Select only a physically passing, replayed and rendered plate component."""
import hashlib,html,json,re
from pathlib import Path

def long_task_block(root, verified_wait=False):
 definition=root/'tasks/h103_long_horizon_v1.json'
 if not definition.exists():return ''
 labels=[('Survey','Observe returned items, protected tableware and the human-occupied approach.'),('Collect cup','Wait for clearance; grasp, lift, place in the cart and release.'),('Collect first plate','Wait for clearance; left pickup → measured right takeover → cart placement.'),('Reobserve','Read the scene again after the first batch.'),('Human return','Verify that human contact moves the later plate into the return zone, then releases it.'),('Collect second plate','Check the new pose and clear path; repeat the complete collection sequence.'),('Verify cart','All three targets stable in their goals; active dishes undisturbed.'),('Retreat','Hands released and robot clear of the collection workspace.')]
 rows=''.join(f'<li><b>{a}.</b> {b}</li>'for a,b in labels)
 evidence=('The harder waiting-and-collection component below passes physical execution, independent clearance/load-transfer checks, recorded human-arm checks and fresh control replay. Two earlier rejected proposals remain archived. This is one plate; the complete multi-batch execution is still pending.' if verified_wait else 'The harder geometry candidate puts a forearm across the approach. Two manipulation trials were rejected during human withdrawal; they are excluded from the successful examples. The repaired human motion passes sampled geometry checks for the isolated plate setup and awaits physical verification. The clip below remains the previously verified one-plate component.')
 return f'''<section id="h103-long-task"><div class="eyebrow">H1-03 · Longer task definition</div><h2>Observe, clear in batches, and leave safely</h2><p>Eight ordered subtasks share one scene and one clock. The robot must wait when current human or utensil geometry blocks its proposed approach. Clearance must remain observed for 0.30 s; the policy cannot read the human’s future schedule.</p><ol>{rows}</ol><p><b>Implemented:</b> ordered evidence evaluator, current-mesh path gate, physical contact/support observations and command admission. <b>Pending:</b> the complete composed robot policy, physical human return, and a verified multi-batch execution.</p><p>{evidence}</p><p><a href="docs/h103_long_horizon.md">Pipeline and evidence</a> · <a href="evaluations/h103_long_task_geometry/index.html">Blocked / withdrawn pose previews (geometry only)</a> · <a href="tasks/h103_long_horizon_v1.json">Task definition</a> · <a href="evaluations/h103_long_task_interface_v3/report.json">Live interface check</a></p></section>'''

def build_selected(root,selection):
 out=root/selection['episode'];report=json.loads((out/'report.json').read_text());replay=json.loads((out/'replay_report.json').read_text());manifest=json.loads((out/'review_manifest.json').read_text())
 if not report['component_passed'] or not replay['passed']:raise ValueError('Rejected demonstration cannot enter successful review')
 for name,digest in report['artifact_sha256'].items():
  if replay['artifact_sha256'].get(name)!=digest or hashlib.sha256((out/name).read_bytes()).hexdigest()!=digest:raise ValueError('Changed replay-bound evidence: '+name)
 for name,digest in manifest['artifact_sha256'].items():
  if hashlib.sha256((out/name).read_bytes()).hexdigest()!=digest:raise ValueError('Changed reviewed artifact: '+name)
 harder=bool(report.get('coordination',{}).get('swept_gate_enabled'))
 coordination=None
 if harder:
  for filename in ('coordination_audit.json','dining_motion_report.json','data_quality.json'):
   evidence=json.loads((out/filename).read_text())
   if not evidence['passed'] or not all(evidence['checks'].values()):raise ValueError('Harder-case audit rejected: '+filename)
   if filename=='dining_motion_report.json' and evidence.get('pose_source')!='recorded physics execution':raise ValueError('Recorded human motion required')
   for name,digest in evidence.get('artifact_sha256',{}).items():
    if hashlib.sha256((out/name).read_bytes()).hexdigest()!=digest:raise ValueError('Changed independent evidence: '+name)
   if filename=='coordination_audit.json':coordination=evidence
 if (out/'presentation.json').exists() and json.loads((out/'presentation.json').read_text()).get('mode')=='render_only':
  food=json.loads((out/'food_presentation_audit.json').read_text())
  if not food['passed'] or not all(food['checks'].values()):raise ValueError('Food presentation audit failed')
  for name,digest in food['artifact_sha256'].items():
   if hashlib.sha256((out/name).read_bytes()).hexdigest()!=digest:raise ValueError('Changed food presentation: '+name)
 rel=out.relative_to(root).as_posix();transfer=report['scope']=='transfer';title='Left pickup → right takeover → cart' if transfer else 'Successful left-hand plate pickup'
 scope='Complete one-plate bimanual clearing component' if transfer else 'Pickup and retained lift only · handover and cart placement are not shown'
 description='The robot waits for the diner’s arm to clear, picks up the blue plate with its left hand, transfers support to its right hand, turns toward the cart, places the plate and withdraws.' if transfer else 'The robot waits for the diner’s arm to clear, grasps the blue plate with its left hand, lifts it and keeps it supported by physical finger contacts.'
 if harder:title='Wait for the diner → left pickup → right takeover → cart'
 duration=report['duration_s'];force=report['maxima']['force_n']
 wait_note=(f'<p><b>Observed wait: {coordination["actual_entry_s"]:.2f} s.</b> The human forearm initially blocks the proposed approach. Robot entry begins after 0.30 s of continuously observed clearance. The timing comes from current geometry, not a scheduled start.</p>' if harder else '')
 extra_links=(f' · <a href="{rel}/coordination_audit.json">Clearance and load-transfer audit</a> · <a href="{rel}/dining_motion_report.json">Recorded human-arm checks</a> · <a href="{rel}/data_quality.json">Data checks</a>' if harder else '')
 presentation_note='<p class="small">Food placement is corrected.</p>' if (out/'presentation.json').exists() else ''
 if selection.get('posture_refinement_pending'):presentation_note+='<p class="small">Wrist-posture refinement is still in development; this clip retains the verified robot motion. <a href="docs/robot_arm_posture.md">Posture checks and current limits</a>.</p>'
 if (out/'presentation.json').exists():extra_links+=f' · <a href="{rel}/presentation.json">Food placement correction</a>'
 if (out/'food_visual_ground_truth.h5').exists():extra_links+=f' · <a href="{rel}/food_visual_ground_truth.h5">Food visual poses</a>'
 study_link='experiments/h103_long_horizon_v1/attempts.json' if harder else 'experiments/h103_bimanual_pose_v3/attempts.json'
 events={e['event']:e['time_s'] for e in json.loads((out/'events.json').read_text())}
 if harder:events['wait_clear']=0.
 chapters='<div class="controls" aria-label="Jump to action">'+''.join(f'<button type="button" onclick="const v=this.closest(\'section\').querySelector(\'video\');v.currentTime={events[name]:.2f};v.play()">{label} · {events[name]:.1f}s</button>' for name,label in ([('wait_clear','Observe / wait')]+[('left_lower','Pickup'),('right_close','Takeover'),('right_lower_cart','Cart placement')]) if name in events)+'</div>'
 player_script="<script>(()=>{const s=document.querySelector('#h103-bimanual')||document;const v=s.querySelector('video');if(!v)return;const buttons=[...s.querySelectorAll('button')];if(location.protocol!=='file:'){buttons.forEach(b=>b.disabled=true);fetch(v.querySelector('source').src).then(r=>{if(!r.ok)throw Error('Video fetch failed');return r.blob()}).then(blob=>{const url=URL.createObjectURL(blob);v.addEventListener('loadedmetadata',()=>buttons.forEach(b=>b.disabled=false),{once:true});v.src=url;v.load();window.addEventListener('pagehide',()=>URL.revokeObjectURL(url),{once:true})}).catch(()=>buttons.forEach(b=>b.disabled=false))}v.addEventListener('play',()=>document.querySelectorAll('video').forEach(other=>{if(other!==v)other.pause()}))})();</script>"
 block=f'''<!-- H103 BIMANUAL START --><section id="h103-bimanual"><div class="eyebrow">H1-03 · Verified plate component</div><h2>{title}</h2><span class="status passed">Physical checks + fresh control replay passed</span><p><b>{scope}.</b> {description}</p>{wait_note}{presentation_note}<video controls playsinline preload="metadata" poster="{rel}/plate_action.jpg" style="width:100%;border-radius:12px"><source src="{rel}/plate_action.webm" type="video/webm"></video>{chapters}<p>{duration:.2f} seconds at simulation speed. No sticky fingertips or task-object attachments. Peak summed plate-contact load on one hand: {force:.2f} N. No forbidden contact events.</p><p><a href="{rel}/index.html"><b>Open the example and its recorded evidence</b></a> · <a href="{rel}/report.json">Physical checks</a> · <a href="{rel}/replay_report.json">Fresh replay</a>{extra_links}</p><p>Visual review is pending. This is a plate component; full H1-03 also includes cup collection and a later plate batch.</p><details><summary>Development records and scene provenance</summary><p><a href="{study_link}">Recorded robot attempts</a> · <a href="docs/h103_bimanual.md">Pipeline</a> · <a href="evaluations/h103_scene/index.html">Photo reference and assets</a> · <a href="evaluations/h103_bimanual_v1/index.html">Earlier rejected plate development</a></p></details></section>{player_script}<!-- H103 BIMANUAL END -->'''
 path=root/'review.html';page=path.read_text()
 page=re.sub(r'<section id="h103-long-task">.*?</section>', '', page, flags=re.S)
 if transfer:
  page=page.replace('H1-03 cup collection is a verified component.', 'H1-03 plate transfer and cup collection are verified components.')
  page=page.replace('<b>Still missing from H1-03:</b> plate collection, physical later human return, reobservation and a second collection batch.', '<b>Outside this cup clip:</b> plate collection (shown separately above), physical later human return, reobservation and a second collection batch.')
  page=page.replace('The cup-to-cart action above is separate; plate collection and full H1-03 remain incomplete.', 'The cup and plate actions above are verified separately; the combined multi-batch H1-03 workflow remains incomplete.')
 page=page.replace('A physical robot plate pickup and full H1-03 episode are still pending.', 'This earlier context clip contains no robot plate manipulation; see the verified plate example above. The combined H1-03 workflow remains incomplete.')
 pattern=r'<!-- H103 BIMANUAL START -->.*?<!-- H103 BIMANUAL END -->'
 if re.search(pattern,page,flags=re.S):page=re.sub(pattern,lambda _:long_task_block(root,harder)+block,page,flags=re.S)
 else:page=page.replace('<!-- H103 COMPONENT START -->',long_task_block(root,harder)+block+'<!-- H103 COMPONENT START -->',1)
 page=re.sub(r'<a href="#h103-bimanual">.*?</a>','',page);page=re.sub(r'(<nav\b[^>]*>)',lambda m:m.group(1)+'<a href="#h103-bimanual">H1-03: successful plate example</a>',page,count=1);path.write_text(page)
 return True
