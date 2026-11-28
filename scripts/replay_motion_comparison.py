"""Replay the archived prefix and new pickup controls in a relocated clone.

This verifies the local comparison's provenance, not a complete table-clearing task.
No checkpoint state is injected: the common start is reconstructed by simulation.
"""
import argparse
import hashlib
import json
import tempfile
from pathlib import Path

import h5py
import numpy as np

from replay_example import ROOT, load, relocate


def replay(episode, output):
    episode = Path(episode).resolve()
    output = Path(output).resolve()
    if output.exists():
        raise ValueError('Use a new output path to preserve previous evidence')
    for name, digest in json.loads((episode / 'files_sha256.json').read_text()).items():
        path = (episode / name).resolve()
        if not path.is_relative_to(episode) or not path.is_file():
            raise ValueError('Missing or unsafe archive member: ' + name)
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError('Archive member changed: ' + name)
    provenance = json.loads((episode / 'package_provenance.json').read_text())
    prefix_count = provenance['prefix_command_count']
    prefix = json.loads((episode / 'baseline_actions.json').read_text())[:prefix_count]
    actions = json.loads((episode / 'actions.json').read_text())
    load('hri_benchmark', episode / 'source/runtime/hri_benchmark/__init__.py', package=True)
    import hri_benchmark.scene as scene
    scene.ROOT = ROOT
    module = load('archived_comparison', episode / 'source/h103_bimanual_trial.py')
    errors = dict.fromkeys(('time', 'qpos', 'qvel', 'ctrl', 'mocap_pos', 'mocap_quat'), 0.)
    with tempfile.TemporaryDirectory(prefix='hri-motion-replay-') as folder:
        working = Path(folder)
        mapping = relocate(episode / 'scene.xml', working / 'scene.xml')
        for name in ('scene.json', 'plan.json', 'turn_plan.json'):
            (working / name).write_bytes((episode / name).read_bytes())
        env, _ = module.setup(working, audit=False, turn=True)

        def compare(data, index):
            for field in errors:
                key = ('ctrl_before_command' if field == 'ctrl' else field) if index is not None else 'terminal_' + field
                expected = data[key][index] if index is not None else data[key][()]
                delta = float(np.max(np.abs(np.asarray(getattr(env.data, field)) - expected), initial=0))
                if not np.isfinite(delta):
                    raise ValueError('Nonfinite state')
                errors[field] = max(errors[field], delta)
            if max(errors.values()) > 1e-8:
                raise ValueError('Fresh control replay diverged: ' + json.dumps(errors))

        for label, commands, filename in (
                ('baseline prefix', prefix, 'baseline_states.h5'),
                ('new pickup', actions, 'trajectory.h5')):
            with h5py.File(episode / filename) as data:
                if len(commands) > len(data['time']) or (label == 'new pickup' and len(commands) != len(data['time'])):
                    raise ValueError('Missing state/action pairs')
                for index, command in enumerate(commands):
                    compare(data, index)
                    env.step(command)
                    if index % 200 == 0:
                        print(f'{label}: {env.data.time:.2f}s, maximum error {max(errors.values()):.3g}', flush=True)
                if label == 'new pickup':
                    compare(data, None)
        result = dict(passed=max(errors.values()) < 1e-8, complete_replay=True,
            scope='Archived prefix plus new local approach/pickup; not a full transfer or H1-03 task',
            baseline_prefix_commands=len(prefix), new_commands=len(actions),
            commands=len(prefix) + len(actions), physics_steps=env.tick,
            end_time_s=float(env.data.time), maximum_errors=errors,
            mode='Fresh declared reset, archived runtime and issued controls; no saved-state injection',
            asset_mapping=mapping, original_evidence_unchanged=True,
            original_scene_sha256=hashlib.sha256((episode / 'scene.xml').read_bytes()).hexdigest(),
            relocated_scene_sha256=hashlib.sha256((working / 'scene.xml').read_bytes()).hexdigest(),
            data_manifest_sha256=hashlib.sha256((episode / 'files_sha256.json').read_bytes()).hexdigest())
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k: v for k, v in result.items() if k != 'asset_mapping'}, indent=2))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--episode', type=Path, default=ROOT / 'demonstrations/motion_design_comparison_v1')
    parser.add_argument('--output', type=Path, default=ROOT / 'evaluations/motion_comparison_portable_replay.json')
    args = parser.parse_args()
    raise SystemExit(0 if replay(args.episode, args.output)['passed'] else 1)
