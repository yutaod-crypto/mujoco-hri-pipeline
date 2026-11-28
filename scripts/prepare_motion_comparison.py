"""Relocate the paired study's baseline geometry inputs for a new design proposal."""
import argparse
from pathlib import Path

from replay_example import ROOT, relocate


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    episode = ROOT / 'demonstrations/motion_design_comparison_v1'
    if not (episode / 'baseline_turn_plan.json').exists():
        parser.error('Run scripts/fetch_motion_comparison.py first')
    args.output.mkdir(parents=True, exist_ok=False)
    relocate(episode / 'scene.xml', args.output / 'scene.xml')
    (args.output / 'turn_plan.json').write_bytes((episode / 'baseline_turn_plan.json').read_bytes())
    (args.output / 'scene.json').write_bytes((episode / 'scene.json').read_bytes())
    for name in ('left_grasp_fit.json', 'right_grasp_fit.json'):
        (args.output / name).write_bytes((episode / 'study_tools' / name).read_bytes())
    print('Geometry inputs prepared; this is not admission for physical execution:', args.output)
