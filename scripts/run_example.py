"""Run one supported scripted controller. Every invocation records a new attempt."""
import argparse
import importlib.util
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('example', choices=('fork', 'cup', 'plate'))
    p.add_argument('--no-render', action='store_true')
    p.add_argument('--out', type=Path)
    args = p.parse_args()
    from bootstrap import bootstrap
    bootstrap()
    if args.example == 'fork':
        if args.out:
            p.error('Fork uses immutable timestamped episode names; omit --out.')
        command = [sys.executable, str(ROOT / 'scripts/fork_example.py'), 'run', '--no-review']
        if args.no_render:
            command.append('--no-render')
        return subprocess.call(command, cwd=ROOT)
    out = (args.out or ROOT / 'demonstrations' / f'{args.example}_{time.time_ns()}').resolve()
    if not out.is_relative_to(ROOT / 'demonstrations') or out.exists():
        p.error('Use a new directory inside this clone\'s demonstrations/ directory.')
    if args.example == 'cup':
        from hri_benchmark.h103_practice import run, replay
        spec = importlib.util.spec_from_file_location('cup_verified', ROOT / 'controllers/cup_verified.py')
        controller = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(controller)
        candidate = json.loads((ROOT / 'configs/cup_verified.json').read_text())
        _, report = run(candidate, case=dict(id='nominal', kind='cup', place=True,
                        object_offset=[0, 0, 0]), out=out, effort=3., controller=controller.action)
        if report['component_passed']:
            verification = replay(out)
            print(json.dumps(dict(episode=str(out), replay_passed=verification['passed'], full_task_success=False)))
            return 0 if verification['passed'] else 1
        return 1
    # Keep the archived verified plate controller separate from development code.
    sys.path.insert(0, str(ROOT / 'controllers/plate_verified/src'))
    import hri_benchmark.scene as scene
    scene.ROOT = ROOT
    path = ROOT / 'controllers/plate_verified/scripts/h103_bimanual_trial.py'
    spec = importlib.util.spec_from_file_location('plate_verified_trial', path)
    trial = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(trial)
    study = ROOT / 'evaluations' / f'plate_run_{time.time_ns()}'
    shutil.copytree(ROOT / 'assets/generated/templates/plate_verified', study)
    (study / 'attempts.json').write_text(json.dumps(dict(physical_trial_budget=1, replay_budget=1, attempts=[])))
    report = trial.run(study, out, 'transfer', [6., 4., 4.], turn=True)
    if not report['component_passed']:
        return 1
    # New examples still require independent human/coordination audits before review.
    print(json.dumps(dict(episode=str(out), physical_component_passed=True,
                         replay_and_independent_audits='required', full_task_success=False)))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
