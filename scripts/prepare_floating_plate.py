"""Prepare the versioned one-plate floating controller in an isolated study.

This reproduces one tested reset and reference. It is not a planner for new object
states, walking, or the complete multi-batch H1-03 task.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / 'controllers/plate_floating_v1'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def expand(source, destination):
    tree = ET.parse(source)
    for element in tree.iter():
        value = element.get('file')
        if value is None:
            continue
        if not value.startswith('@REPO_ROOT@/assets/'):
            raise ValueError('Unmapped package asset: ' + value)
        asset = (ROOT / value.removeprefix('@REPO_ROOT@/')).resolve()
        if not asset.is_relative_to(ROOT / 'assets') or not asset.is_file():
            raise ValueError('Missing package asset: ' + value)
        element.set('file', str(asset))
    tree.write(destination, encoding='unicode')


def prepare(output, budget=2):
    if not 1 <= budget <= 5:
        raise ValueError('Choose a bounded budget of 1 to 5 trials')
    manifest = json.loads((PACKAGE / 'manifest.json').read_text())
    if not manifest['complete_one_plate_verified']:
        raise ValueError('Controller package is not admitted')
    for name, digest in manifest['files_sha256'].items():
        if sha(PACKAGE / name) != digest:
            raise ValueError('Modified pinned controller file: ' + name)
    out = Path(output)
    out.mkdir(parents=True, exist_ok=False)
    for name in ('initial_standing.npz', 'baseline_plan.json', 'baseline_scene.json'):
        shutil.copyfile(PACKAGE / name, out / name)
    for name in ('scene', 'calibration'):
        expand(PACKAGE / (name + '.template.xml'), out / (name + '.xml'))
    shutil.copytree(PACKAGE / 'reference', out / 'reference')
    admission_path = out / 'reference/admission.json'
    admission = json.loads(admission_path.read_text())
    admission['source_scene_sha256'] = admission['scene_sha256']
    admission['scene_sha256'] = sha(out / 'scene.xml')
    admission['relocation_only'] = True
    admission_path.write_text(json.dumps(admission, indent=2))
    (out / 'study.json').write_text(json.dumps(dict(
        scope='one plate: observed wait, left pickup, bimanual placement, release and lowered arms',
        physical_local_trial_budget=budget, from_reset_trial_budget=budget,
        local_attempts=[], full_attempts=[], status='prepared',
        controller_package_sha256=sha(PACKAGE / 'manifest.json'),
        inputs_sha256={name:sha(out/name) for name in (
            'scene.xml','calibration.xml','initial_standing.npz',
            'baseline_plan.json','baseline_scene.json')},
        no_attachments=True, no_model_friction_or_effort_changes=True), indent=2))
    print(out)
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output')
    parser.add_argument('--budget', type=int, default=2)
    args = parser.parse_args()
    prepare(args.output, args.budget)
