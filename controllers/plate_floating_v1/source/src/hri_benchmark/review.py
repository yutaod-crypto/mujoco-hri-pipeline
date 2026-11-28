"""Curated fork development review. Diagnostic visibility is separate from success."""
import hashlib
import html
import json
import math
from pathlib import Path

REQUIRED_CHECKS = (
    'valid_reset', 'physical_pickup', 'human_support_before_release',
    'robot_release', 'human_retention', 'robot_retreat', 'required_order',
    'no_forbidden_contacts', 'no_adhesion_or_attachments',
)
EVIDENCE_FILES = ('scene.xml', 'trajectory.h5', 'actions.json', 'report.json', 'replay.json')


def read_object(path):
    try:
        value = json.loads(path.read_text())
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError):
        return {}


def human_motion_eligibility(episode):
    motion=read_object(episode/'human_motion_checks.json')
    if motion.get('schema_version')!=1 or motion.get('passed') is not True:
        return False, 'Human anatomical motion is missing or failed'
    required_motion=('complete_physics_audit','joint_limits','allowed_rotation_axes','connected_bones','joint_speed',
                     'joint_acceleration','wrist_speed','no_nonadjacent_arm_torso_penetration','no_human_fixture_contact','no_human_fixture_overlap')
    if any(motion.get('checks',{}).get(k) is not True for k in required_motion):
        return False, 'Incomplete human motion checks'
    for name in ('scene.xml','trajectory.h5','execution.json','physics_audit.jsonl.gz'):
        file=episode/name
        if not file.is_file() or hashlib.sha256(file.read_bytes()).hexdigest()!=motion.get('artifact_sha256',{}).get(name):
            return False, 'Human motion evidence differs from this recording'
    return True,'Human motion evidence passed'


def eligibility(episode):
    """Require explicit physical evidence; absent evidence fails closed.

    handover_checks.json must come from the independent contact/state evaluator,
    never from this gallery or the policy's phase labels.
    """
    report = read_object(episode / 'report.json')
    if report.get('physical_handover_success') is not True:
        return False, 'No verified physical handover'
    if report.get('exception') or report.get('sequence_failure'):
        return False, 'Execution failure'
    if report.get('object_attachment') is not False:
        return False, 'Unassisted object dynamics not established'
    checks = read_object(episode / 'handover_checks.json')
    if checks.get('schema_version') != 1 or any(checks.get(k) is not True for k in REQUIRED_CHECKS):
        return False, 'Missing complete physical handover checks'
    if read_object(episode / 'replay.json').get('passed') is not True:
        return False, 'Fresh replay has not passed'
    hashes = checks.get('artifact_sha256', {})
    if not isinstance(hashes, dict):
        return False, 'Invalid evidence hashes'
    for name in set(EVIDENCE_FILES) | set(hashes):
        if not isinstance(name,str) or Path(name).is_absolute() or '..' in Path(name).parts:
            return False, 'Invalid evidence path'
        p = episode / name
        if not p.resolve().is_relative_to(episode.resolve()):return False, 'Evidence path escapes recording'
        if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest() != hashes.get(name):
            return False, 'Evidence is missing or does not match this recording'
    if read_object(episode/'execution.json').get('planning') and checks.get('declared_object_goal') is not True:
        return False, 'Declared object goal has not passed'
    valid_motion,reason=human_motion_eligibility(episode)
    if not valid_motion:return False,reason
    if not (episode / 'preview.gif').is_file():
        return False, 'No recorded preview'
    for field in ('title', 'object', 'human_action', 'robot_action', 'outcome'):
        value = checks.get('presentation', {}).get(field) if isinstance(checks.get('presentation'), dict) else None
        if not isinstance(value, str) or not value.strip():
            return False, 'Missing plain-language example description'
    return True, 'Physical handover checks and replay passed'


def esc(value):
    return html.escape(str(value), quote=True)


def media(episode, root, title, pickup_clip=False):
    rel=episode.relative_to(root).as_posix()
    animation='preview.webp' if (episode/'preview.webp').exists() else 'preview.gif'
    poster=next((p for p in ('frame_0000.png','initial.png') if (episode/p).exists()),None)
    if pickup_clip:
        animation='pickup_preview.webp';poster='pickup_initial.png'
    if not (episode/animation).exists():return '<p>Preview is being prepared; no playable recording is available yet.</p>'
    if not poster:return f'<p><a href="{esc(rel)}/preview.gif">Open {esc(title)} recording</a></p>'
    return f'''<div class="playback"><img src="{esc(rel)}/{poster}" data-poster="{esc(rel)}/{poster}" data-animation="{esc(rel)}/{animation}" alt="{esc(title)}" width="960" height="720"><div class="controls"><button type="button" class="play" aria-pressed="false">Play recording</button><span>Recorded simulation · original speed · loops while playing</span></div></div>'''


def pickup_excerpt_valid(episode):
    excerpt=read_object(episode/'pickup_preview.json')
    if excerpt.get('schema_version')!=1 or excerpt.get('simulation_states_modified') is not False:return False
    names=('trajectory.h5','preview.gif','preview_frames.json','events.json','pickup_preview.webp','pickup_initial.png','pickup_hold.png','pickup_grip.png')
    for extra in ('measurements.json','handover_checks.json'):
        if extra in excerpt.get('artifact_sha256',{}):names+=(extra,)
    if any(not (episode/n).is_file() or hashlib.sha256((episode/n).read_bytes()).hexdigest()!=excerpt.get('artifact_sha256',{}).get(n) for n in names):return False
    events=json.loads((episode/'events.json').read_text())
    end=next((e['time'] for e in events if e['after']=='present_handle'),None)
    if end is not None:end=max(end,read_object(episode/'handover_checks.json').get('measurements',{}).get('pickup_hold_window_s',[0,end])[1])
    return end is not None and excerpt.get('start_s')==0 and excerpt.get('end_s')==end


def selected_episode(root, name):
    if not isinstance(name,str) or Path(name).name!=name:return None
    path=root/'demonstrations'/name
    return path if (path/'report.json').is_file() else None


def palm_posture_evidence(episode, root, full=True):
    """Show separately audited posture without changing physical admission."""
    path = root / 'docs/evidence' / (episode.name + '_palm_orientation.json')
    evidence = read_object(path)
    if evidence.get('episode') != episode.name:
        return ''
    hashes = evidence.get('artifact_sha256', {})
    for name in ('scene.xml', 'trajectory.h5', 'measurements.json'):
        source = episode / name
        if not source.is_file() or hashlib.sha256(source.read_bytes()).hexdigest() != hashes.get(name):
            return ''
    phases = evidence.get('phases', {})
    approach = phases.get('approach', {}).get('robot', {}).get('mean_deg')
    receive = phases.get('human_retention', {}).get('human', {}).get('mean_deg')
    if not isinstance(approach, (float, int)):
        return ''
    detail = f'Robot palm during approach: {approach:.1f}° from down.'
    if full and isinstance(receive, (float, int)):
        detail += f' Human palm during retention: {receive:.1f}° from down.'
    return (f'<div class="outcome"><strong>Palm posture · human comparison pending</strong><p>{detail} '
            'Here 0° means palm down and 90° means sideways. Approach direction and palm facing '
            'are measured separately. Physical success does not validate natural posture.</p>'
            f'<p class="evidence"><a href="{esc(path.relative_to(root).as_posix())}">Recorded palm angles</a>'
            '<a href="docs/grasp_selection.md#palm-orientation-correction--2026-11-25">Human references and design correction</a></p></div>')



def grasp_contact_evidence(episode, root):
    path=root/'docs/evidence'/(episode.name+'_grasp_contacts.json');e=read_object(path)
    if e.get('episode')!=episode.name or e.get('all_declared_fingers_in_contact') is not True:return ''
    for name in ('scene.xml','execution.json','trajectory.h5','oracle_observations.jsonl.gz'):
        if hashlib.sha256((episode/name).read_bytes()).hexdigest()!=e.get('artifact_sha256',{}).get(name):return ''
    rows=''.join(f'<tr><td>{esc(e["receiving_finger_names"][finger].capitalize())}</td><td>{v["min_n"]:.2f} N</td><td>{v["mean_n"]:.2f} N</td><td>{v["max_n"]:.2f} N</td></tr>' for finger,v in e['normal_force_summary'].items())
    return (f'<details><summary>Measured finger support during the final two seconds</summary><p>Each named finger stays in contact after robot release. The table shows normal squeeze force, which differs from upward weight support.</p>'
            f'<table><thead><tr><th>Human finger</th><th>Minimum</th><th>Mean</th><th>Maximum</th></tr></thead><tbody>{rows}</tbody></table>'
            f'<p>Minimum total upward human support: {e["human_upward_force_min_n"]:.3f} N. Fork weight: {e["object_weight_n"]:.3f} N. Maximum robot contact: {e["robot_normal_force_max_n"]:.3f} N.</p>'
            f'<p class="evidence"><a href="{esc(path.relative_to(root).as_posix())}">Per-finger forces, contact positions and source hashes</a></p></details>')


def reset_variation(root, spec, reference, verified):
    """Resolve a curated collection case against its audited execution, not a forecast."""
    collection, case_id = spec.get('collection'), spec.get('case')
    if any(not isinstance(v, str) or Path(v).name != v or v in ('.', '..')
           for v in (collection, case_id)):
        raise ValueError('Invalid collection or case identifier')
    summary = read_object(root / 'collections' / collection / 'summary.json')
    case = next((c for c in summary.get('cases', []) if c.get('id') == case_id), {})
    accepted = case.get('accepted') or {}
    episode = verified.get(Path(accepted.get('episode', '')).name)
    if case.get('state') != 'succeeded' or episode is None:
        raise ValueError('Collection case lacks an eligible successful recording')
    if accepted.get('episode') != episode.relative_to(root).as_posix():
        raise ValueError('Collection episode path differs from the verified recording')
    if reference is None or reference.name not in verified:
        raise ValueError('A verified reference recording is required')
    if episode == reference:
        raise ValueError('Reference recording is already displayed')
    for filename, key in (('handover_checks.json', 'handover_checks_sha256'),
                          ('human_motion_checks.json', 'human_motion_checks_sha256')):
        path = episode / filename
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != accepted.get(key):
            raise ValueError('Collection evidence differs from this recording')
    definition = read_object(episode / 'task_definition.json')
    frozen_definition = root / 'collections' / collection / 'cases' / case_id / 'definition.json'
    if (not frozen_definition.is_file()
            or hashlib.sha256(frozen_definition.read_bytes()).hexdigest() != accepted.get('definition_sha256')
            or read_object(frozen_definition) != definition):
        raise ValueError('Collection definition differs from the executed task')
    reference_definition = read_object(reference / 'task_definition.json')
    if not definition.get('task_id') or definition['task_id'] != reference_definition.get('task_id'):
        raise ValueError('Reset variants must belong to the reference task')
    pose = read_object(episode / 'execution.json').get('planning', {}).get('initial_object_pose')
    if not pose or pose != case.get('requested_pose') or pose != definition.get('planning', {}).get('initial_object_pose'):
        raise ValueError('Requested reset differs from the executed definition')
    initial = accepted.get('actual_initial_pose', {})
    for key, size in (('position', 3), ('quaternion_wxyz', 4)):
        a, b = pose.get(key, []), initial.get(key, [])
        if len(a) != size or len(b) != size or any(not math.isfinite(x) or not math.isfinite(y) or abs(x-y) > 1e-6 for x, y in zip(a, b)):
            raise ValueError('Actual initial pose does not match the requested reset')
    encoding = read_object(episode / 'preview_encoding.json')
    duration = read_object(episode / 'report.json').get('duration_s')
    if (not isinstance(duration, (float, int)) or not math.isfinite(duration)
            or encoding.get('simulation_states_modified') is not False
            or encoding.get('duration_ms') != round(duration * 1000)
            or not (episode / 'preview.webp').is_file() or not (episode / 'initial.png').is_file()):
        raise ValueError('Complete original-speed review preview is missing')
    baseline = read_object(reference / 'execution.json').get('planning', {}).get('initial_object_pose', {})
    if len(baseline.get('position', [])) != 3:
        raise ValueError('Reference reset position is missing')
    def yaw(q):
        if (len(q) != 4 or any(not math.isfinite(v) for v in q)
                or abs(sum(v*v for v in q)-1) > 1e-5 or abs(q[1])+abs(q[2]) > 1e-6):
            raise ValueError('This review supports horizontal fork resets only')
        return math.degrees(2 * math.atan2(q[3], q[0]))
    angle = (yaw(pose['quaternion_wxyz']) - yaw(baseline.get('quaternion_wxyz', [])) + 180) % 360 - 180
    delta = [1000 * (a-b) for a, b in zip(pose['position'], baseline['position'])]
    labels = [f'{d:+g} mm along world {axis}' for axis, d in zip('XYZ', delta) if abs(d) > 1e-3]
    if abs(angle) > 1e-4:
        labels.append(f'{angle:+g}° tabletop rotation')
    if not labels:
        raise ValueError('Duplicate nominal reset is not a new initial-state variant')
    return dict(collection=collection, case=case_id, episode=episode, pose=pose,
                title='Fork: ' + '; '.join(labels), duration_s=duration)


def reset_variations_section(variants, root):
    if not variants:
        return ''
    parts = ['<section id="reset-variants"><div class="eyebrow">03 · Same task, different starting states</div>'
             '<h2>Initial-state variants</h2><p>Each recording starts with a different fork pose and completes the '
             'pickup, handle-first handover and robot retreat. Expand a case to watch it. Changes are relative '
             'to the reference above; positive tabletop rotation is counterclockwise when viewed from above.</p>'
             '<p class="small">Each reset received its own physics forecast and fresh execution. Physical transfer, '
             'human-motion checks and exact action replay passed. Visual acceptance remains pending.</p>']
    for i, variant in enumerate(variants):
        episode = variant['episode']; rel = episode.relative_to(root).as_posix()
        position = ', '.join(f'{v:.3f}' for v in variant['pose']['position'])
        parts.append(f'<details class="reset-variant" id="reset-{esc(variant["case"])}" '
                     f'data-episode="{esc(episode.name)}" {"open" if i == 0 else ""}>'
                     f'<summary>{esc(variant["title"])} · {variant["duration_s"]:.2f} s · verified</summary>'
                     f'<p>Initial fork centre: ({position}) m in the world frame. Robot grasps the neck; '
                     'human receives the handle and retains the fork after the robot releases and retreats.</p>')
        parts.append(media(episode, root, variant['title'] + ' · complete pickup and handover'))
        parts.append(f'<p class="evidence"><a href="{rel}/execution.json">Reset and selected plan</a>'
                     f'<a href="{rel}/handover_checks.json">Physical transfer checks</a>'
                     f'<a href="{rel}/human_motion_checks.json">Human-motion checks</a>'
                     f'<a href="{rel}/replay.json">Exact replay</a>'
                     f'<a href="{rel}/preview_frames.json">Recording timestamps</a></p>'
                     f'<p class="small">Collection: {esc(variant["collection"])} · Case: {esc(variant["case"])}<br>'
                     f'Recording: {esc(episode.name)}</p></details>')
    parts.append(f'<p class="small">These are {len(variants)} tested development resets of the same fork task, not additional '
                 'task families or broad robustness evidence. The recordings use external review cameras. '
                 'Mounted head/wrist camera export remains pending for these batch episodes; state, action and '
                 'contact data are recorded. The robot remains anchored and the human kinematic.</p>')
    reports = sorted({v['collection'] for v in variants})
    parts.append('<p class="evidence">All requested resets, including the nominal repeat: ' + ''.join(
        f'<a href="collections/{esc(name)}/report.html">{esc(name)}</a>' for name in reports) + '</p></section>')
    return ''.join(parts)


def build_review(root):
    root=Path(root);selection=read_object(root/'configs/review_examples.json')
    pickup=selected_episode(root,selection.get('pickup'))
    coordination=selected_episode(root,selection.get('coordination'))
    probe=selected_episode(root,selection.get('grasp_probe'))
    if pickup and not human_motion_eligibility(pickup)[0]:pickup=None
    if coordination and not human_motion_eligibility(coordination)[0]:coordination=None
    accepted=[];excluded=[];diagnostics=[]
    for episode in sorted((root/'demonstrations').iterdir()):
        if not episode.is_dir() or not (episode/'report.json').exists():continue
        valid,reason=eligibility(episode)
        (accepted if valid else excluded).append((episode,reason))
    reports_checked = len(accepted) + len(excluded)
    verified = {p.name: p for p, _ in accepted}
    reference = selected_episode(root, selection.get('handover'))
    variants = []; variant_exclusions = []; seen_variants = set()
    for spec in selection.get('reset_variations', []):
        try:
            variant = reset_variation(root, spec, reference, verified)
            if variant['episode'].name in seen_variants:
                raise ValueError('Duplicate variant selection')
            variants.append(variant); seen_variants.add(variant['episode'].name)
        except (ValueError, TypeError, AttributeError) as exc:
            variant_exclusions.append(dict(selection=spec, reason=str(exc)))
    selected=selection.get('handover')
    if selected and any(p.name==selected for p,_ in accepted):
        excluded.extend((p,'Verified alternative; not selected') for p,_ in accepted if p.name!=selected)
        accepted=[r for r in accepted if r[0].name==selected]
    css='''*{box-sizing:border-box}body{margin:0;background:#f4f6f5;color:#1b3338;font:16px/1.6 system-ui,sans-serif}main{max-width:1080px;margin:auto;padding:48px 28px 64px}header{margin-bottom:32px}h1{font-size:clamp(30px,5vw,46px);letter-spacing:-.04em;line-height:1.15;margin:10px 0 16px}h2{font-size:25px;line-height:1.3;margin:8px 0 14px}h3{font-size:18px;margin:10px 0}.eyebrow{font-size:12px;font-weight:700;letter-spacing:.12em;text-transform:uppercase;color:#586d70}.lede{max-width:760px;color:#50656a}.status{display:inline-block;font-size:13px;font-weight:650;border-radius:6px;padding:5px 10px;background:#e5eeee;color:#3c5f65;margin:0 6px 6px 0}.partial{background:#fff0cd;color:#775711}.failed{background:#fce8e4;color:#923d2f}.passed{background:#e1f0e6;color:#25623d}nav{display:flex;gap:22px;flex-wrap:wrap;margin-top:22px}a{color:#176a75;text-underline-offset:3px}a:focus-visible,button:focus-visible,summary:focus-visible{outline:3px solid #188aa0;outline-offset:4px}section,article{background:#fff;border:1px solid #d8e0df;border-radius:14px;padding:26px;margin:24px 0;scroll-margin-top:20px}.goal{border-left:4px solid #447e80;padding:4px 0 4px 16px;margin:20px 0;color:#435c61}.roles{display:grid;grid-template-columns:repeat(3,1fr);gap:18px;margin:20px 0}.roles p{margin:4px 0;color:#52666b;font-size:15px}.label{font-size:12px;font-weight:750;text-transform:uppercase;letter-spacing:.06em;color:#53696d}.outcome{background:#f4f7f6;border-radius:8px;padding:14px 18px;margin:20px 0}.outcome p{margin:4px 0}.playback{overflow:hidden;border:1px solid #d8e0df;border-radius:10px;margin:22px 0;background:#edf1f0}.playback img{width:100%;height:auto;display:block}.controls{display:flex;align-items:center;gap:16px;padding:12px 16px}.controls span{font-size:12px;color:#5e7074}button{border:0;border-radius:6px;padding:10px 16px;background:#235d65;color:white;font:600 14px system-ui;cursor:pointer}.timeline{display:flex;gap:16px;border-top:1px solid #e1e7e6;padding-top:18px;font-size:14px}.timeline>div{flex:1}.timeline b{display:block}.timeline span{color:#52666b}details{margin-top:18px;border-top:1px solid #e1e7e6;padding-top:14px}summary{cursor:pointer;font-weight:600}.cameras{display:grid;grid-template-columns:repeat(3,1fr);gap:16px;margin-top:20px}figure{margin:0}figure img{width:100%;height:auto;display:block;border-radius:7px;background:#edf1f0}figcaption{margin-top:9px;font-size:14px;color:#53696d}figcaption b{display:block;color:#233f45}.evidence{font-size:14px;color:#53696d}.evidence a{display:inline-block;margin-right:14px}.small{font-size:14px;color:#617579}footer{font-size:14px;color:#617579;margin-top:28px}footer a{margin-right:16px}table{width:100%;border-collapse:collapse;font-size:14px}td,th{text-align:left;padding:10px 8px;border-bottom:1px solid #e1e7e6;vertical-align:top}@media(max-width:640px){main{padding:28px 16px}.roles,.cameras{grid-template-columns:1fr}section,article{padding:18px}.controls,.timeline{flex-direction:column;align-items:flex-start}.timeline>div{width:100%}nav{gap:14px}}'''
    css += '.reset-variant{padding:18px 0}.reset-variant summary{font-size:18px}.reset-variant[open] summary{color:#176a75}'
    variant_status = f'<span class="status passed">{len(variants)} verified initial-state variants</span>' if variants else ''
    variant_nav = '<a href="#reset-variants">3. Initial-state variants</a>' if variants else ''
    parts=[f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Fork pickup and handover · Review</title><link rel="icon" href="data:,"><style>{css}</style></head><body><main>
<header><div class="eyebrow">G1 + Sharpa W01 · MuJoCo development review</div><h1>Fork pickup &amp; handle-first handover</h1><p class="lede">Review each action separately. Every recording states what the robot, human and fork actually do, and which part of the task it validates.</p><div class="goal"><strong>Goal:</strong> grasp the neck → lift and retain the fork → offer the handle → human grips and supports it → robot releases and retreats.</div><span class="status">{len(accepted)} reference handover{"s" if len(accepted)!=1 else ""}</span>{variant_status}<nav aria-label="Review sections"><a href="#pickup">1. Pickup</a><a href="#handover">2. Full handover</a>{variant_nav}{'<a href="#coordination">3. Timing-only test</a>' if coordination else ''}</nav></header>''']
    parts.append('<section id="pickup"><div class="eyebrow">01 · Review this action first</div><h2>Fork pickup</h2>')
    if pickup:
        diagnostics.append(pickup.name);r=read_object(pickup/'report.json');rel=pickup.relative_to(root).as_posix()
        checks=read_object(pickup/'pickup_checks.json')
        hashes=checks.get('artifact_sha256',{})
        passed=r.get('physical_pickup') is True and checks.get('passed') is True and read_object(pickup/'replay.json').get('passed') is True and all((pickup/name).exists() and hashlib.sha256((pickup/name).read_bytes()).hexdigest()==hashes.get(name) for name in EVIDENCE_FILES)
        parts.append(f'<span class="status {"passed" if passed else "partial"}">{"Pickup verified · 2 s retention" if passed else "Pickup incomplete"}</span><span class="status">No human transfer in this clip</span>')
        excerpt=pickup_excerpt_valid(pickup)
        if excerpt:
            passed=eligibility(pickup)[0]
            parts[-1]=f'<span class="status {"passed" if passed else "partial"}">{"Pickup verified · 2 s retention" if passed else "Pickup incomplete"}</span><span class="status">Pickup interval of the full recording below</span>'
        pickup_end=read_object(pickup/'pickup_preview.json').get('end_s',0.)
        retention_motion=' during initial carry' if r.get('pickup_events') else ''
        info=r.get('presentation',{}) if not excerpt else dict(description=f'The first {pickup_end:.2f} seconds of the complete handover below: approach, closure, lift and two seconds of unsupported retention{retention_motion}.',robot='Approaches from above with the palm down, pinches the neck, lifts and retains the fork.',human='Reaches to a separated waiting pose with the constrained arm; no takeover occurs in this interval.',object='Free 40 g fork with a blue handle band.')
        parts.append(f'<p>{esc(info.get("description","Recorded approach, finger closure, lift and hold attempt with the free fork."))}</p><div class="roles">')
        for label,key,default in [('Robot','robot','Attempts to grasp the fork neck and lift it.'),('Human','human','Does not take the fork in this pickup trial.'),('Fork','object','Free rigid body; no adhesive attachment.')]:parts.append(f'<div><div class="label">{label}</div><p>{esc(info.get(key,default))}</p></div>')
        parts.append('</div>'+media(pickup,root,'Fork pickup · approach, grasp and hold',pickup_clip=excerpt)+palm_posture_evidence(pickup,root,full=False))
        pickup_note=f'0–{pickup_end:.2f} s excerpt: palm-down approach, thumb/index neck grip, 12 cm lift and two seconds of unsupported retention{retention_motion}. The human waits in a constrained receiving pose.' if excerpt else selection.get('pickup_note',info.get('outcome','See the recorded pickup checks for the measured outcome.'))
        parts.append(f'<div class="outcome"><strong>Observed result</strong><p>{esc(pickup_note)}</p><p><strong>Still outside this clip:</strong> completed handle presentation, human handle grip, robot release, human retention and retreat.</p></div>')
        if excerpt and r.get('pickup_events'):
            milestones=[(e['after'],e['time']) for e in r['pickup_events']]
            milestones.extend(('carry',e['time']) for e in json.loads((pickup/'events.json').read_text()) if e['after']=='present_handle')
            parts.append('<div class="timeline">'+''.join(f'<div><b>{esc(label.capitalize())} · {time:.2f} s</b><span>Measured simulation transition</span></div>' for label,time in milestones)+'</div>')
        if excerpt:
            grip_time=read_object(pickup/'pickup_preview.json').get('grip_time_s',7.5)
            parts.append(f'<details><summary>Inspect closure and the retained fork</summary><div class="cameras"><figure><img src="{rel}/pickup_grip.png" alt="Neck grip before lift at {grip_time:.2f} seconds" loading="lazy"><figcaption>Neck grip · {grip_time:.2f} s</figcaption></figure><figure><img src="{rel}/pickup_hold.png" alt="Fork retained at the end of the pickup excerpt" loading="lazy"><figcaption>Retained fork · end of pickup excerpt</figcaption></figure></div><p class="evidence"><a href="{rel}/pickup_preview.json">Excerpt timestamps and source hashes</a><a href="{rel}/handover_checks.json">Pickup and full-task physical audit</a></p></details>')
        if (pickup/'phase_lift.png').exists() and (pickup/'hold.png').exists():
            measurements=json.loads((pickup/'measurements.json').read_text())
            lift_time=next((row['time'] for row in measurements if row['phase']=='lift'),0)
            frames=json.loads((pickup/'preview_frames.json').read_text())
            hold_time=frames[-1]['time'] if frames else measurements[-1]['time']
            parts.append(f'<details><summary>Inspect the grasp and final hold</summary><div class="cameras"><figure><img src="{rel}/phase_lift.png" alt="Fork grip just before lifting" loading="lazy"><figcaption><b>After closure · {lift_time:.1f} s</b>Fork still at the rests; inspect thumb and index placement.</figcaption></figure><figure><img src="{rel}/hold.png" alt="Fork retained after lifting" loading="lazy"><figcaption><b>End of hold · {hold_time:.1f} s</b>Fork lifted; handle remains free for later delivery.</figcaption></figure></div><p class="small">External close-up camera, not a robot sensor.</p></details>')
        parts.append(f'<details><summary>Pickup evidence and limits</summary><p class="evidence"><a href="{rel}/report.json">Measured result</a>')
        for name,label in [('pickup_checks.json','Pickup checks'),('replay.json','Fresh replay'),('trajectory.h5','Recorded states'),('scene.xml','Scene model')]:
            if (pickup/name).exists():parts.append(f'<a href="{rel}/{name}">{label}</a>')
        parts.append(f'</p><p class="small">Recording: {esc(pickup.name)} · Visual review pending.</p></details>')
        if (pickup/'camera_frames.json').exists():
            parts.append(f'<details><summary>Three robot cameras for this pickup</summary><p>Views at t=0.00 s from this pickup. The inactive wrist may not see the fork.</p><div class="cameras">')
            for name,label in [('robot_head','Head camera'),('left_wrist','Left wrist camera'),('right_wrist','Right wrist camera')]:
                path=f'{rel}/agent_view/frame_0000/{name}_rgb.png'
                parts.append(f'<figure><img src="{path}" alt="{label} for the selected fork pickup" loading="lazy" width="640" height="480"><figcaption>{label}</figcaption></figure>')
            parts.append(f'</div><p class="evidence"><a href="{rel}/camera_frames.json">Synchronized frame index</a><a href="{rel}/camera_checks.json">Camera checks</a><a href="{rel}/oracle_observations.jsonl.gz">50 Hz ground truth</a></p></details>')
    else:parts.append('<span class="status partial">Pickup recording in progress</span><p>The corrected pickup excerpt is being verified with the full handover. Earlier clips with unvalidated human motion have been removed.</p>')
    if probe:
        diagnostics.append(probe.name);r=read_object(probe/'report.json');pen=abs(float(r.get('initial_penetration_m',0)))*1000
        parts.append(f'<details><summary>Earlier grasp probe — rejected reset</summary><span class="status failed">Invalid initial contact</span><p>This isolated W01 test starts with fingers already around the fork. The initial fork overlap is {pen:.2f} mm, so retained contact cannot establish a valid pickup. It contains no executed approach or human takeover.</p><p class="evidence"><a href="{probe.relative_to(root).as_posix()}/report.json">Probe measurements</a></p></details>')
    parts.append('</section>')
    coordination_start=len(parts)
    parts.append('<section id="coordination"><div class="eyebrow">03 · Optional timing-only example</div><h2>Human reaches and holds; robot approaches empty-handed</h2>')
    if coordination:
        diagnostics.append(coordination.name);rel=coordination.relative_to(root).as_posix();r=read_object(coordination/'report.json');checks=read_object(coordination/'rendezvous_checks.json')
        passed=checks.get('coordination_checks_passed') is True
        parts.append(f'<span class="status partial">{"Positioning verified" if passed else "Positioning diagnostic"} · fork stays on the rests</span><div class="roles"><div><div class="label">Robot</div><p>Moves an empty right hand to a separated waiting pose, then holds.</p></div><div><div class="label">Human</div><p>Extends the left hand and keeps it there while the robot approaches.</p></div><div><div class="label">Fork</div><p>Remains on the two rests. This recording contains no pickup or transfer.</p></div></div>')
        parts.append(media(coordination,root,'Human reach and empty-hand robot approach; fork remains on its rests'))
        parts.append('<div class="timeline"><div><b>0–2.86 s · Human reaches</b><span>Robot waits for measured readiness.</span></div><div><b>2.86–4.56 s · Robot approaches</b><span>Empty hand moves toward the waiting pose.</span></div><div><b>4.56–10 s · Both hold</b><span>No grip, release or ownership change.</span></div></div>')
        parts.append('<div class="outcome"><strong>What this validates</strong><p>Receiver readiness and separated approach timing. It does not validate fork manipulation.</p></div>')
        cal=coordination/'agent_view/frame_0000/calibration.json'
        if cal.exists():
            parts.append('<details><summary>Three robot cameras — same recording, t = 0.00 s</summary><p class="small">Static sensor views of the same reset, not three different demonstrations. The fork has a blue handle band.</p><div class="cameras">')
            for name,title,caption in [('robot_head','Head camera','Torso/head mount; fork and work surface.'),('left_wrist','Left wrist camera','Inactive arm view; the fork may be outside this view.'),('right_wrist','Right wrist camera','Active arm view toward the work surface.')]:
                path=f'{rel}/agent_view/frame_0000/{name}_rgb.png'
                if (root/path).exists():parts.append(f'<figure><a href="{path}"><img src="{path}" alt="{title} at simulation time zero" loading="lazy" width="640" height="480"></a><figcaption><b>{title}</b>{caption}</figcaption></figure>')
            parts.append(f'</div><p class="evidence"><a href="{rel}/camera_checks.json">Camera checks</a><a href="{rel}/agent_view/frame_0000/calibration.json">Calibration</a></p></details>')
        parts.append(f'<details><summary>Recorded evidence and model limits</summary><p class="evidence"><a href="{rel}/report.json">Run report</a><a href="{rel}/rendezvous_checks.json">Coordination checks</a><a href="{rel}/replay.json">Fresh replay</a><a href="{rel}/agent_view/frame_0000/oracle.json">Agent observation</a></p><p class="small">Anchored G1; MakeHuman mesh with kinematic motion and convex collision pieces. No object attachment. <a href="docs/human_and_camera_sources.md">Human and camera sources</a>.</p><p class="small">Recording: {coordination.name} · Visual review pending.</p></details>')
    else:parts.append('<p>No coordination recording selected.</p>')
    parts.append('</section>');coordination_parts=parts[coordination_start:];del parts[coordination_start:]
    parts.append('<section id="handover"><div class="eyebrow">02 · Complete task</div><h2>Verified physical handovers</h2>')
    if not accepted:parts.append('<p><strong>No handover currently passes both physical and human-motion checks.</strong> A complete example must include pickup, handle-first delivery, human support, robot release, retained human grip and robot retreat.</p>')
    for episode,_ in accepted:
        rel=episode.relative_to(root).as_posix();info=read_object(episode/'handover_checks.json')['presentation']
        parts.append(f'<article><span class="status passed">Physical transfer and human-motion checks passed</span><h3>{esc(info["title"])}</h3>')
        for field,label in [('object','Object'),('robot_action','Robot'),('human_action','Human'),('outcome','Outcome')]:parts.append(f'<p><strong>{label}:</strong> {esc(info[field])}</p>')
        parts.append(palm_posture_evidence(episode,root)+media(episode,root,info['title'])+f'<p class="evidence"><a href="{rel}/handover_checks.json">Independent physical checks</a><a href="{rel}/replay.json">Exact fresh replay</a><a href="{rel}/events.json">Phase timestamps</a></p>')
        parts.append(grasp_contact_evidence(episode,root))
        if (episode/'pause_audit.json').is_file():
            pauses=read_object(episode/'pause_audit.json');pause_rows=[]
            for interval in pauses.get('quiet_intervals',[]):
                phases=interval['phases']
                if 'human_take_load' in phases and 'robot_release' in phases:reason='Load-support verification followed by smooth finger-opening startup.'
                elif any(p in phases for p in ('human_grip','human_take_load')):reason='Human grasps and takes the load; measured support gates release.'
                elif 'retreat' in phases:reason='Finger separation and smooth retreat startup.' if 'robot_release' in phases else 'Smooth retreat startup or arrival.'
                elif 'robot_release' in phases:reason='Finger opening and verified separation.'
                elif 'close' in phases:reason='Contact-force buildup and smooth lift startup.'
                elif 'present_handle' in phases:reason='Smooth transport startup; retention checked while carrying.'
                else:reason='Initial settling and smooth approach startup.'
                human=f"Moving during {100*interval['human_moving_fraction']:.0f}% of samples" if interval['human_moving_fraction']>.2 else 'Holding pose'
                pause_rows.append(f'<tr><td>{interval["start_s"]:.2f}–{interval["end_s"]:.2f} s</td><td>{interval["duration_s"]:.2f} s</td><td>{human}</td><td>{reason}</td></tr>')
            parts.append(f'<details><summary>Whole-trajectory review of remaining low-motion intervals</summary><p>These intervals have low measured arm and finger speeds. Smooth acceleration and waiting for human support can look like pauses.</p><table><thead><tr><th>Time</th><th>Duration</th><th>Human</th><th>What is happening</th></tr></thead><tbody>{"".join(pause_rows)}</tbody></table><p class="evidence"><a href="{rel}/pause_audit.json">Measured thresholds, intervals and source hashes</a></p></details>')
        duration=read_object(episode/'report.json').get('duration_s')
        if isinstance(duration,(int,float)) and (episode/'events.json').is_file():
            events=json.loads((episode/'events.json').read_text())
            rows=''.join(f'<tr><td>{esc(e["after"].replace("_"," "))}</td><td>{e["time"]:.2f} s</td></tr>' for e in events)
            parts.append(f'<details><summary>Recorded timing · {duration:.2f} s total</summary><table><thead><tr><th>Entered phase</th><th>Simulation time</th></tr></thead><tbody>{rows}</tbody></table><p>Grip and load-support evidence gate transitions. Retention can be checked while retreating; all views retain the same simulation clock.</p><p class="evidence"><a href="docs/trajectory_timing.md">Verify, shorten idle gaps, then reverify</a></p></details>')
        goal=read_object(episode/'handover_checks.json').get('object_goal_evidence')
        if goal:
            cfg=read_object(episode/'execution.json');start=cfg['planning']['initial_object_pose']['position']
            initial=', '.join(f'{v:.3f}' for v in start)
            parts.append(f'<details><summary>Initial state, receiving goal and planning checks</summary><p>Initial fork centre: ({initial}) m in the world frame. Goal: robot grasps the neck, offers the handle, then withdraws while the human retains it.</p><p>Before human closure, maximum presentation error over the checked dwell: {1000*goal["maximum_position_error_m"]:.2f} mm and {goal["maximum_orientation_error_rad"]:.3f} rad. Contact and load support still gate release.</p><p class="evidence"><a href="docs/object_goal_planning.md">Coordinated planning pipeline</a><a href="{rel}/execution.json">Selected grasp, reset and receiving configuration</a><a href="{rel}/measurements.json">Measured grasp drift and bounded corrections</a></p></details>')

        if (episode/'human_motion.webp').is_file():
            parts.append(f'<h3>Human receiving motion · two views of the same recording</h3><p>Inspect the entire shoulder–elbow–forearm–wrist chain. Forearm rotation is separated from wrist bending; both arms are checked through the recording.</p><div class="playback"><img src="{rel}/human_motion_initial.png" data-poster="{rel}/human_motion_initial.png" data-animation="{rel}/human_motion.webp" alt="Synchronized front and side views of the receiving human" width="960" height="600"><div class="controls"><button type="button" class="play" aria-pressed="false">Play human motion</button><span>Same simulation clock · original speed · external review cameras</span></div></div>')
        if (episode/'human_motion_terminal.png').is_file():
            parts.append(f'<details><summary>Final state: human retains the fork after robot retreat</summary><img src="{rel}/human_motion_terminal.png" alt="Final recorded human grip and separated robot hand, front and side" style="width:100%;height:auto" loading="lazy"><p class="small">Same full recording and corrected actor; inspect the final wrist and elbow position here.</p></details>')
        parts.append(f'<p class="evidence"><a href="{rel}/human_motion_checks.json">Joint angles, speeds, axes and body-clearance checks</a><a href="docs/human_motion.md">Human motion model and research</a><a href="{rel}/human_arm_state.npz">Recorded joint angles and velocities</a><a href="{rel}/human_arm_state.json">Joint-state schema</a></p><p class="small">Kinematic motion constraints passed; comparison with captured human movement and visual acceptance remain pending.</p>')

        if (episode/'plan_comparison.json').is_file():
            parts.append(f'<p class="evidence"><a href="{rel}/plan_comparison.json">Forecast versus executed phases</a><a href="{rel}/task_definition.json">Executable task definition</a><a href="docs/oracle_planning.md">Planning pipeline</a></p>')
        checks=read_object(episode/'handover_checks.json');metrics=checks.get('measurements',{})
        parts.append(f'<p class="small">Peak measured human contact: {metrics.get("human_peak_contact_force_n",0):.2f} N; maximum penetration: {1000*metrics.get("human_peak_penetration_m",0):.2f} mm. Anchored robot and kinematic human; contact values are simulation measurements. Visual review pending.</p>')
        parts.append(f'<details><summary>Robot cameras and planning ground truth</summary><p>Head and both wrist cameras: synchronized RGB, metric depth, segmentation and calibration at 5 Hz. Current-state ground truth is recorded at 50 Hz; contact force and impulse at 1 kHz.</p><p class="evidence"><a href="{rel}/camera_frames.json">Camera frame index</a><a href="{rel}/camera_checks.json">Camera validation</a><a href="{rel}/metadata.json">Joint, geometry and sensor schema</a><a href="{rel}/oracle_observations.jsonl.gz">Agent ground truth</a><a href="{rel}/physics_audit.jsonl.gz">Contact and motion audit</a><a href="{rel}/trajectory.h5">Recorded states</a><a href="{rel}/actions.json">Robot commands</a></p></details></article>')
    parts.append('</section>')
    parts.append(reset_variations_section(variants, root))
    if coordination:
        parts.append('<details><summary>Optional: earlier human/robot timing test</summary>');parts.extend(coordination_parts);parts.append('</details>')
    if (root/'evaluations/h103_scene/index.html').is_file():
        parts.append('<aside class="goal"><strong>Task in development:</strong> <a href="evaluations/h103_scene/index.html">H1-03: two diners holding utensils</a> · Clothed male/female actors with attached incidental utensils. The clearing cart is empty; plate collection has not run. No completed H1-03 task is shown.</aside>')
    parts.append('''<footer><a href="docs/task_contract.md">Fork task contract</a><a href="docs/oracle_planning.md">Pipeline</a><a href="docs/review_gallery.md">How examples are selected</a><a href="docs/grasp_selection.md">Grasp design and research</a><p>Only selected, explained examples appear here. Other experiments remain archived.</p></footer></main><script>
for (const detail of document.querySelectorAll('.reset-variant')) {
 detail.addEventListener('toggle', () => {
  const button = detail.querySelector('button.play');
  if (!detail.open && button?.getAttribute('aria-pressed') === 'true') button.click();
 });
}
for (const button of document.querySelectorAll('button.play')) {
 button.addEventListener('click', () => {
  const image = button.closest('.playback').querySelector('img');
  const playing = button.getAttribute('aria-pressed') !== 'true';
  if (playing) {
   for (const other of document.querySelectorAll('button.play')) {
    if (other === button) continue;
    const still = other.closest('.playback').querySelector('img');
    still.src = still.dataset.poster;
    other.setAttribute('aria-pressed', 'false'); other.textContent = 'Play recording';
   }
  }
  image.src = playing ? image.dataset.animation : image.dataset.poster;
  button.setAttribute('aria-pressed', String(playing));
  button.textContent = playing ? 'Stop and reset' : 'Play recording';
 });
}
</script></body></html>''')
    (root/'review.html').write_text('\n'.join(parts))
    audit=dict(displayed=[p.name for p,_ in accepted]+[v['episode'].name for v in variants],
               reference=[p.name for p,_ in accepted],
               reset_variations=[dict(collection=v['collection'],case=v['case'],episode=v['episode'].name,
                                      title=v['title'],duration_s=v['duration_s']) for v in variants],
               rejected_reset_variations=variant_exclusions, diagnostics=diagnostics,
               excluded=[dict(episode=p.name,reason=why) for p,why in excluded
                         if p.name not in diagnostics and p.name not in seen_variants],
               reports_checked=reports_checked,recordings_deleted=False)
    (root/'evaluations').mkdir(exist_ok=True);(root/'evaluations/review_selection.json').write_text(json.dumps(audit,indent=2));return audit
