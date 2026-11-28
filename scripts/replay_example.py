"""Fresh control replay of a downloaded example, with archived code and relocated assets.

Original evidence is never rewritten. Only file locations in a temporary MJCF copy
change; the output separately identifies the original scene and relocated scene.
"""
import argparse
import hashlib
import importlib.util
import json
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def load(name, path, package=False):
    spec = importlib.util.spec_from_file_location(name, path,
        submodule_search_locations=[str(path.parent)] if package else None)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def relocate(source, destination):
    tree = ET.parse(source)
    changes = []
    for element in tree.iter():
        name = element.get('file')
        if not name:
            continue
        if '/assets/' in name:
            relative = 'assets/' + name.split('/assets/', 1)[1]
            path = (ROOT / relative).resolve()
        elif not Path(name).is_absolute():
            path = (source.parent / name).resolve()
        else:
            raise ValueError('Unmapped absolute asset reference: ' + name)
        if not path.is_relative_to(ROOT) or not path.is_file():
            raise ValueError('Asset unavailable in this clone: ' + name)
        element.set('file', str(path))
        changes.append(dict(original=name, relative=path.relative_to(ROOT).as_posix(),
                            sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    tree.write(destination, encoding='unicode')
    return changes


def replay(name, max_steps=None, output=None):
    from fetch_examples import sha
    manifest = json.loads((ROOT / 'examples/manifest.json').read_text())
    item = manifest['examples'][name]
    episode = ROOT / item['episode']
    for filename, expected in item['parts']['core']['files_sha256'].items():
        if not (ROOT / filename).is_file() or sha(ROOT / filename) != expected:
            raise ValueError('Missing or modified example; run fetch_examples.py first: ' + filename)
    kind = item['kind']
    package = episode / 'source' if kind == 'fork' else episode / 'source/src/hri_benchmark'
    load('hri_benchmark', package / '__init__.py', package=True)
    import hri_benchmark.scene as scene
    scene.ROOT = ROOT
    sys.path.insert(0, str(episode))
    actions = json.loads((episode / 'actions.json').read_text())
    with tempfile.TemporaryDirectory(prefix='hri-replay-') as folder:
        working = Path(folder)
        changes = relocate(episode / 'scene.xml', working / 'scene.xml')
        if kind == 'fork':
            module = load('archived_fork', episode / 'source.py')
            config = json.loads((episode / 'execution.json').read_text())
            config['environment']['audit'] = False
            env = module.setup(working / 'scene.xml', config)
            human_inputs = json.loads((episode / 'human_inputs.json').read_text())
        elif kind == 'cup':
            from hri_benchmark.h103_practice import PracticeEnv, initialize
            from hri_benchmark.dining_scene import DiningHumans
            config = json.loads((episode / 'execution.json').read_text())
            env = PracticeEnv(working / 'scene.xml', human=DiningHumans(), ready_reset=False,
                profile='faster', interpolate_ik=True, audit=False, target='returned_' + config['case']['kind'])
            initialize(env, config['candidate'], config['case'])
        else:
            for filename in ('scene.json', 'plan.json', 'turn_plan.json'):
                (working / filename).write_bytes((episode / filename).read_bytes())
            module = load('archived_plate', episode / 'source/scripts/h103_bimanual_trial.py')
            env, _ = module.setup(working, audit=False, turn=True)
        errors = dict.fromkeys(('time', 'qpos', 'qvel', 'mocap_pos', 'mocap_quat'), 0.)
        count = len(actions) if max_steps is None else min(max_steps, len(actions))
        with h5py.File(episode / 'trajectory.h5') as data:
            if len(actions) != len(data['time']):
                raise ValueError('Missing action/state pairs')
            if 'ctrl_before_command' in data:
                errors['ctrl'] = 0.

            def compare(index=None):
                for field in errors:
                    key = ('ctrl_before_command' if field == 'ctrl' else field) if index is not None else 'terminal_' + field
                    expected = data[key][index] if index is not None else data[key][()]
                    error = float(np.max(np.abs(np.asarray(getattr(env.data, field)) - expected), initial=0))
                    if not np.isfinite(error):
                        raise ValueError('Nonfinite replay state')
                    errors[field] = max(errors[field], error)

            for i, command in enumerate(actions[:count]):
                compare(i)
                if kind == 'fork':
                    env.human.set_inputs(env.model, env.data, human_inputs[i])
                env.step(command)
                if i % 250 == 0:
                    print(f'{name}: {env.data.time:.2f}s; max error {max(errors.values()):.3g}', flush=True)
                if max(errors.values()) > 1e-7:
                    raise ValueError('Replay diverged; this run is not verified')
            compare(None if count == len(actions) else count)
        result = dict(example=name, passed=max(errors.values()) < 1e-8,
            complete_replay=count == len(actions), commands=count,
            mode='fresh declared reset; archived runtime and issued controls; no state playback',
            maximum_errors=errors, original_scene_sha256=sha(episode / 'scene.xml'),
            relocated_scene_sha256=sha(working / 'scene.xml'), asset_mapping=changes,
            original_evidence_unchanged=True)
    destination = output or ROOT / 'evaluations' / f'{name}_portable_replay.json'
    if destination.exists():
        raise ValueError('Use a new --output path to preserve previous replay evidence')
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k: v for k, v in result.items() if k != 'asset_mapping'}, indent=2))
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('example', choices=json.loads((ROOT / 'examples/manifest.json').read_text())['examples'])
    p.add_argument('--max-steps', type=int, help='Explicit partial smoke check; never a complete replay')
    p.add_argument('--output', type=Path)
    a = p.parse_args()
    if a.max_steps is not None and a.max_steps <= 0:
        p.error('--max-steps must be positive')
    result = replay(a.example, a.max_steps, a.output)
    raise SystemExit(0 if result['passed'] else 1)
