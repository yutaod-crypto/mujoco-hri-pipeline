"""Bind a complete physics forecast to its inputs before a fresh execution.

This is the privileged state-oracle track. The receiver model is known to this
planner. It is not a vision-only or unknown-human benchmark result.
"""
import gzip
import hashlib
import json
from pathlib import Path
from hri_benchmark.scene import ROOT

CONTROL_FILES = [
    'scripts/fork_handover.py', 'scripts/full_fork_policy.py',
    'scripts/coordinated_fork_search.py', 'scripts/receiving_hand.py', 'scripts/release_hand.py', 'scripts/convex_clearance.py',
] + ['src/hri_benchmark/' + name + '.py' for name in (
    'workcell_env', 'hand_control', 'human', 'human_arm', 'observations', 'contact_metrics',
    'object_plan', 'coordination', 'grasp_gate', 'rendezvous', 'fork', 'scene')]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def source_hashes():
    return {name: sha(ROOT/name) for name in CONTROL_FILES}



def verify_source_snapshot(episode):
    for name in CONTROL_FILES:
        file=Path(name).name
        frozen=episode/('source.py' if file=='fork_handover.py' else file) if name.startswith('scripts/') else episode/'source'/file
        if not frozen.is_file() or sha(frozen)!=sha(ROOT/name):
            raise ValueError('Forecast control snapshot differs from current source: '+name)


def input_hashes(definition):
    spec = json.loads(Path(definition).read_text())
    return {str(Path(definition).resolve().relative_to(ROOT)): sha(definition),
            **{spec[k]: sha(ROOT/spec[k]) for k in ('candidate_file', 'receiver_file')}}


def export_plan(episode, definition, destination):
    """Export only a fully verified virtual rollout as an execution proposal."""
    episode, destination = Path(episode), Path(destination)
    checks = json.loads((episode/'handover_checks.json').read_text())
    if checks.get('passed') is not True:
        raise ValueError('A failed forecast cannot authorize execution')
    motion=json.loads((episode/'human_motion_checks.json').read_text())
    if motion.get('passed') is not True:
        raise ValueError('Human motion checks failed')
    for name,expected in motion['artifact_sha256'].items():
        if sha(episode/name)!=expected:raise ValueError('Human motion evidence changed: '+name)
    # Recheck artifact integrity; previews are deliberately unnecessary for planning.
    for name, expected in checks['artifact_sha256'].items():
        if sha(episode/name) != expected:
            raise ValueError('Forecast evidence changed: ' + name)
    verify_source_snapshot(episode)
    spec = json.loads(Path(definition).read_text())
    from audit_palm_orientation import audit, design_checks
    posture = audit(episode)
    robot_posture = design_checks(posture, full=False)
    if spec['constraints'].get('robot_pickup_palm_down') and not robot_posture['passed']:
        raise ValueError('Forecast does not satisfy palm-down pickup')
    events = json.loads((episode/'events.json').read_text())
    phase_times = {'initial': 0., **{e['after']: e['time'] for e in events}}
    waypoints, initial = {}, None
    with gzip.open(episode/'oracle_observations.jsonl.gz', 'rt') as stream:
        for line in stream:
            obs = json.loads(line)
            if initial is None:
                initial = obs
            for phase, t in phase_times.items():
                if phase not in waypoints and obs['time'] >= t-1e-8:
                    waypoints[phase] = dict(time_s=obs['time'], bodies={
                        name: obs['bodies'][name] for name in
                        ('fork', 'right_hand_C_MC', 'human_wrist.L')})
    cfg = json.loads((episode/'execution.json').read_text())
    candidate = json.loads((ROOT/spec['candidate_file']).read_text())[spec['candidate_index']]
    receiver = json.loads((ROOT/spec['receiver_file']).read_text())
    if spec.get('planning'):
        from hri_benchmark.object_plan import resolve_inputs
        candidate,receiver=resolve_inputs(json.loads((ROOT/spec['candidate_file']).read_text()),receiver,spec['planning'],cfg['selection'])
        if cfg.get('planning')!=spec['planning']:raise ValueError('Planning request differs from task')
    if cfg['candidate'] != candidate or cfg['receiver'] != receiver or cfg['recording_budget_seconds'] != spec['seconds']:
        raise ValueError('Task definition does not match the forecast configuration')
    import mujoco
    model = mujoco.MjModel.from_xml_path(str(episode/'scene.xml'))
    body = model.body('fork').id
    geometry = []
    for g in range(model.ngeom):
        if model.geom_bodyid[g] == body and model.geom_contype[g]:
            geometry.append(dict(name=model.geom(g).name, type=int(model.geom_type[g]),
                                 position_local_m=model.geom_pos[g].tolist(),
                                 quaternion_wxyz=model.geom_quat[g].tolist(),
                                 half_sizes_m=model.geom_size[g].tolist(),
                                 friction=model.geom_friction[g].tolist()))
    plan = dict(selection=cfg.get('selection'),object_goal=spec.get('planning',{}).get('goal'),schema_version=1, track='state_oracle', uses_known_receiver_model=True,
                scope='Pickup, transport, handle grasp, measured load transfer, release and retreat',
                forecast_episode=str(episode.relative_to(ROOT)),
                forecast_checks_sha256=sha(episode/'handover_checks.json'),
                input_sha256=input_hashes(definition), source_sha256=source_hashes(),
                model_sha256=sha(episode/'scene.xml'),
                object=dict(name='fork', mass_kg=float(model.body_mass[body]),
                            inertia_kg_m2=model.body_inertia[body].tolist(),
                            inertial_position_local_m=model.body_ipos[body].tolist(),
                            inertial_quaternion_wxyz=model.body_iquat[body].tolist(),
                            initial_state=initial['bodies']['fork'], geometry=geometry),
                grasp=dict(robot_candidate=cfg['candidate'], receiver=cfg['receiver']),
                predicted_events=events, predicted_waypoints=waypoints,
                physical_checks={k: v for k, v in checks.items() if isinstance(v, bool)},
                robot_pickup_posture=robot_posture,
                execution_rule='Fresh environment; same bounded controllers, with measured transition gates. Forecast times never trigger ownership transfer.',
                limitation='Exact configured simulator forecast; no robustness, hardware or unknown-human guarantee.')
    if spec.get('planning'):
        record=json.loads((episode/'search_record.json').read_text());search_path=ROOT/record['report']
        plan['search']=dict(path=record['report'],sha256=sha(search_path))
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(plan, indent=2)+'\n')
    return plan


def validate_plan(path, definition):
    plan = json.loads(Path(path).read_text())
    if plan.get('schema_version') != 1 or plan.get('track') != 'state_oracle':
        raise ValueError('Unsupported oracle plan')
    if plan['input_sha256'] != input_hashes(definition) or plan['source_sha256'] != source_hashes():
        raise ValueError('Plan inputs or control sources changed; plan again')
    if plan.get('search'):
        search_path=(ROOT/plan['search']['path']).resolve()
        if not search_path.is_relative_to(ROOT/'plans') or sha(search_path)!=plan['search']['sha256']:
            raise ValueError('Search evidence changed')
    episode = (ROOT/plan['forecast_episode']).resolve()
    if not episode.is_relative_to(ROOT/'demonstrations'):
        raise ValueError('Forecast must be in demonstrations')
    if sha(episode/'handover_checks.json') != plan['forecast_checks_sha256']:
        raise ValueError('Forecast checks changed')
    checks = json.loads((episode/'handover_checks.json').read_text())
    if checks.get('passed') is not True:
        raise ValueError('Forecast did not pass')
    for name, expected in checks['artifact_sha256'].items():
        p = (episode/name).resolve()
        if not p.is_relative_to(episode) or sha(p) != expected:
            raise ValueError('Forecast evidence changed: '+name)
    if json.loads(Path(definition).read_text()).get('planning'):
        cfg=json.loads((episode/'execution.json').read_text())
        if plan.get('selection')!=cfg.get('selection') or plan.get('object_goal')!=cfg['planning']['goal']:
            raise ValueError('Selected configuration or goal differs from the verified forecast')
        if not plan.get('search') or plan['model_sha256']!=sha(episode/'scene.xml'):
            raise ValueError('Missing search evidence or mismatched forecast model')
    verify_source_snapshot(episode)
    return plan


def compare_execution(plan, episode):
    """Report actual events alongside the prediction, without granting success."""
    events = json.loads((episode/'events.json').read_text())
    predicted = {e['after']: e['time'] for e in plan['predicted_events']}
    actual = {e['after']: e['time'] for e in events}
    return dict(predicted_phase_time_s=predicted, actual_phase_time_s=actual,
                maximum_phase_time_error_s=max((abs(actual[p]-t) for p,t in predicted.items()
                                                if p in actual), default=None),
                missing_phases=[p for p in predicted if p not in actual],
                model_matches_forecast=sha(episode/'scene.xml') == plan['model_sha256'])
