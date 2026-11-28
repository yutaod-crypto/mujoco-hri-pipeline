"""Validate, run and audit the explicitly supported held-receiver diagnostic.

The phase descriptions are an authoring contract, not an arbitrary-code DSL.
Only the execution section configures runtime; other profiles need an adapter.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys

from .scene import ROOT
from .human_profiles import PROFILES,ACTIONS

DEFAULT_DEFINITION = ROOT / 'tasks/fork_handle.json'
BLOCKERS = [
    'This legacy definition configures empty-hand coordination only',
    'Use tasks/fork_handover_example.json with scripts/fork_example.py for the full fork example',
    'Full transfer parameters are not supplied by this legacy execution section',
    'Manual H2-02 tool return/reset remains outside the fork delivery example',
]

PHASES = ['receiver_ready', 'pickup', 'standoff', 'delivery', 'shared_support', 'release', 'retention', 'retreat']


def validate_definition(spec):
    errors = []
    if not isinstance(spec, dict):
        return ['Definition must be a JSON object']
    required = {'schema_version', 'task_id', 'title', 'source', 'implementation', 'scene', 'execution', 'constraints', 'roles', 'phases', 'observations', 'evaluation'}
    for key in sorted(required - spec.keys()):
        errors.append(f'Missing section: {key}')
    for key in sorted(spec.keys() - required):
        errors.append(f'Unknown section: {key}')
    if spec.get('schema_version') != 1:
        errors.append('Only schema_version 1 is supported')
    adapter=spec.get('implementation')
    is_fork=adapter=='fork_receive_v1'
    if adapter not in ('held_receive_v2','fork_receive_v1'):
        errors.append('No runtime adapter for this implementation')
    for key in ('task_id', 'title'):
        if not isinstance(spec.get(key), str) or not spec[key].strip():
            errors.append(f'{key} must be a nonempty string')

    def section(name, keys):
        value = spec.get(name)
        if not isinstance(value, dict):
            errors.append(f'{name} must be an object')
            return {}
        for key in keys:
            if key not in value or value[key] in ('', [], {}):
                errors.append(f'Missing {name}.{key}')
        return value

    section('source', ['manual', 'related_task', 'relationship', 'threshold_provenance'])
    scene = section('scene', ['builder', 'robot', 'human', 'object_body', 'layout', 'reference_document', 'reset', 'units'])
    for k, v in {'builder': 'hri_benchmark.workcell.build_workcell', 'object_body': 'fork' if is_fork else 'package_0'}.items():
        if scene.get(k) != v:
            errors.append(f'{adapter} requires scene.{k}={v!r}; add an adapter to change it')
    expected_units = dict(position='m', angle='rad', time='s', force='N', quaternion='wxyz', pose_frame='world')
    if scene.get('units') != expected_units:
        errors.append('Scene units/frame must match the implemented world-metre/radian/wxyz API')
    execution = section('execution', ['seconds', 'profile', 'human_mode', 'human_delay', 'human_pause', 'receive_object'])
    if set(execution) - {'seconds', 'profile', 'human_mode', 'human_delay', 'human_pause', 'receive_object','human_profile','human_action','rendezvous_motion','camera_hz','object_kind','interpolate_ik'}:
        errors.append('Unknown execution field; unsupported runtime settings are not silently ignored')
    if execution.get('object_kind','fork') != ('fork' if is_fork else 'packages'):errors.append('Object kind must match the scene adapter')
    if type(execution.get('interpolate_ik',False)) is not bool:errors.append('interpolate_ik must be boolean')
    seconds = execution.get('seconds')
    if type(seconds) not in (float, int) or not math.isfinite(seconds) or not 8 <= seconds <= 120 or abs(seconds / .02 - round(seconds / .02)) > 1e-8:
        errors.append('Diagnostic seconds must be 8–120 and a multiple of 0.02')
    if execution.get('profile') not in ('smooth', 'legacy', 'faster'):
        errors.append('Unknown motion profile')
    for k, v in dict(human_mode='held_receive', human_delay=0., human_pause=0., receive_object=None).items():
        if execution.get(k) != v:
            errors.append(f'held_receive_v2 requires execution.{k}={v!r}')
    if execution.get('human_profile','adult_170_medium') not in PROFILES: errors.append('Unknown human profile')
    if execution.get('human_action','reach_hold') not in ACTIONS: errors.append('Unknown human action')
    if execution.get('rendezvous_motion','minimum_jerk') not in ('linear','minimum_jerk'): errors.append('Unknown rendezvous motion')
    camera_hz=execution.get('camera_hz',5)
    if type(camera_hz) not in (int,float) or not math.isfinite(camera_hz) or camera_hz<=0 or camera_hz>50 or abs(50/camera_hz-round(50/camera_hz))>1e-9: errors.append('Camera rate must divide 50 Hz')
    constraints = section('constraints', ['adhesion', 'object_attachments', 'object_pose_overrides', 'friction_inflation', 'human_robot_contact_allowed_in_diagnostic', 'note'])
    for key in ('adhesion', 'object_attachments', 'object_pose_overrides', 'friction_inflation', 'human_robot_contact_allowed_in_diagnostic'):
        if constraints.get(key) is not False:
            errors.append(f'constraints.{key} must be false')
    section('roles', ['human', 'robot', 'ownership'])
    phases = spec.get('phases')
    if not isinstance(phases, list) or not all(isinstance(p, dict) for p in phases):
        errors.append('phases must be a list of phase objects')
    else:
        if [p.get('id') for p in phases] != PHASES:
            errors.append('Phase order must include readiness, pickup, standoff, delivery, support, release, retention and retreat')
        for p in phases:
            for key in ('id', 'entry', 'human_action', 'robot_action', 'exit_evidence', 'on_failure', 'implementation'):
                if not isinstance(p.get(key), str) or not p[key].strip():
                    errors.append(f'Phase {p.get("id")}: missing {key}')
    obs = section('observations', ['policy', 'private', 'rates', 'camera_sampling'])
    if obs.get('rates') != dict(physics_hz=1000, policy_hz=50, contact_audit_hz=1000, clearance_check_hz=50):
        errors.append('Observation rates do not match the implemented adapter')
    section('evaluation', ['diagnostic_success', 'handover_success', 'full_manual_success', 'failure_labels', 'promotion_cases', 'human_review'])
    return errors


def preflight(spec, track='rendezvous'):
    errors = validate_definition(spec)
    if track not in ('rendezvous', 'handover'):
        errors.append('Unknown track')
    blockers = list(BLOCKERS) if track == 'handover' else []
    return dict(definition_valid=not errors, errors=errors, requested_track=track,
                runnable=not errors and not blockers, blockers=blockers,
                full_handover_available=False, manual_task_complete=False,
                scope='Positioning diagnostic only',
                configuration_semantics='execution configures runtime; phases are documented contracts, not executable expressions')


def run_definition(path, track='rendezvous', render=True):
    spec = json.loads(Path(path).read_text())
    result = preflight(spec, track)
    if not result['runnable']:
        raise ValueError(json.dumps(result, indent=2))
    # Import physics only once validation has succeeded.
    from .workcell_demo import record, replay
    episode = record(**spec['execution'], render=render, task_definition=spec)
    report = json.loads((episode / 'report.json').read_text())
    result.update(episode=str(episode), definition_sha256=hashlib.sha256((episode / 'task_definition.json').read_bytes()).hexdigest(),
                  diagnostic_passed=False, physical_handover_success=False, full_HRI_success=False, human_review='pending')
    (episode / 'pipeline_result.json').write_text(json.dumps(result, indent=2))
    try:
        if report['exception']:
            raise RuntimeError(report['exception'])
        replay(episode)
        subprocess.run([sys.executable, str(ROOT / 'scripts/check_rendezvous.py'), str(episode)], check=True)
        checks = json.loads((episode / 'rendezvous_checks.json').read_text())
        result['diagnostic_passed'] = bool(checks['coordination_checks_passed'] and report['sequence_failure'] is None)
        result['evaluation_error'] = None
    except Exception as exc:
        result['evaluation_error'] = repr(exc)
    (episode / 'pipeline_result.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['validate', 'run'])
    parser.add_argument('definition', nargs='?', type=Path, default=DEFAULT_DEFINITION)
    parser.add_argument('--track', choices=['rendezvous', 'handover'], default='rendezvous')
    parser.add_argument('--no-render', action='store_true')
    args = parser.parse_args(argv)
    try:
        if args.command == 'run':
            result = run_definition(args.definition, args.track, not args.no_render)
            return 0 if result['diagnostic_passed'] else 1
        result = preflight(json.loads(args.definition.read_text()), args.track)
        print(json.dumps(result, indent=2))
        return 0 if result['runnable'] else 2
    except (OSError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 2


if __name__ == '__main__':
    sys.exit(main())
