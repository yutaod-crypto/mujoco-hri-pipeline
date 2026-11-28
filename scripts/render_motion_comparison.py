"""Recompute the paired comparison from downloaded states; optionally render it.

Rendering needs ffmpeg on PATH or FFMPEG_BINARY set to its executable.
"""
import argparse
import hashlib
import json
import shutil
import tempfile
from pathlib import Path

from compare_reach_recordings import compare
from replay_example import ROOT, relocate


def run(output, render=False):
    episode = ROOT / 'demonstrations/motion_design_comparison_v1'
    if output.exists():
        raise ValueError('Use a fresh output directory')
    for name, digest in json.loads((episode / 'files_sha256.json').read_text()).items():
        path = (episode / name).resolve()
        if not path.is_relative_to(episode) or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError('Missing or changed original recording: ' + name)
    with tempfile.TemporaryDirectory(prefix='hri-paired-review-') as temporary:
        folders = [Path(temporary) / name for name in ('baseline', 'new')]
        for folder in folders:
            folder.mkdir()
            relocate(episode / 'scene.xml', folder / 'scene.xml')
        baseline, candidate = folders
        for target in ('trajectory.h5', 'actions.json', 'measurements.json', 'events.json', 'report.json', 'replay_report.json'):
            source = 'baseline_' + ('states.h5' if target == 'trajectory.h5' else target)
            shutil.copyfile(episode / source, baseline / target)
            shutil.copyfile(episode / target, candidate / target)
        shutil.copyfile(episode / 'physics_audit.jsonl.gz', candidate / 'physics_audit.jsonl.gz')
        result = compare(baseline, candidate, output)
        if not result['passed']:
            raise ValueError('Comparison checks failed; no media admitted')
        if render:
            from render_reach_comparison import render as render_recordings
            render_recordings(baseline, candidate, output)
        (output / 'derivation.json').write_text(json.dumps(dict(
            source='demonstrations/motion_design_comparison_v1',
            original_recording_inputs_verified=True,
            scene_asset_paths_relocated=True,
            note='Output scene hashes refer to relocated temporary scenes, not altered original evidence'), indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--render', action='store_true')
    args = parser.parse_args()
    run(args.output.resolve(), args.render)
