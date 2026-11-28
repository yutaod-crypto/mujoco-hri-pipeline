"""Run the versioned floating one-plate controller in a prepared study."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT/'controllers/plate_floating_v1'


def validate_study(study, ledger, checkpoint=None):
    """Do not resume state after model, reset, human or grasp assumptions change."""
    required={'scene.xml','calibration.xml','initial_standing.npz',
              'baseline_plan.json','baseline_scene.json'}
    hashes=ledger.get('inputs_sha256',{})
    if set(hashes)!=required:
        raise ValueError('Study input fingerprints are missing; prepare a new study')
    for name,digest in hashes.items():
        if hashlib.sha256((study/name).read_bytes()).hexdigest()!=digest:
            raise ValueError('Changed study input: '+name)
    if checkpoint:
        if checkpoint.parent.parent!=study:
            raise ValueError('Checkpoint must belong to this prepared study')
        report=json.loads((checkpoint.parent/'report.json').read_text())
        if report['scene_sha256']!=hashes['scene.xml'] or report['calibration_sha256']!=hashes['calibration.xml']:
            raise ValueError('Checkpoint model/calibration mismatch')
        original=json.loads((checkpoint.parent/'source/manifest.json').read_text())
        package=json.loads((PACKAGE/'source/manifest.json').read_text())
        if original!=package:
            raise ValueError('Checkpoint controller changed; use a separately audited development repair')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('study', type=Path)
    parser.add_argument('name')
    parser.add_argument('--reference', type=Path)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--max-duration', type=float, default=100.)
    parser.add_argument('--check', action='store_true', help='Validate/import package and model without a physical trial')
    args = parser.parse_args()
    study = args.study.resolve()
    manifest_path = PACKAGE/'manifest.json'
    manifest = json.loads(manifest_path.read_text())
    if not manifest['complete_one_plate_verified']:
        raise ValueError('Controller package is not admitted')
    for name, digest in manifest['files_sha256'].items():
        if hashlib.sha256((PACKAGE/name).read_bytes()).hexdigest() != digest:
            raise ValueError('Changed versioned controller file: '+name)
    ledger = json.loads((study/'study.json').read_text())
    if ledger['controller_package_sha256'] != hashlib.sha256(manifest_path.read_bytes()).hexdigest():
        raise ValueError('Study was prepared for a different controller package')
    reference = (args.reference or study/'reference').resolve()
    checkpoint = args.checkpoint.resolve() if args.checkpoint else None
    validate_study(study,ledger,checkpoint)
    source = PACKAGE/'source'
    sys.path.insert(0, str(source/'src'))
    import hri_benchmark.scene as scene
    scene.ROOT = ROOT
    spec = importlib.util.spec_from_file_location('versioned_floating_trial', source/'floating_plate_trial.py')
    trial = importlib.util.module_from_spec(spec); spec.loader.exec_module(trial)
    # The archived runtime copies relative src/ files into each recording.
    # Use its own source directory so provenance follows the actual imported code.
    os.chdir(source)
    if args.check:
        model = trial.mujoco.MjModel.from_xml_path(str(study/'scene.xml'))
        calibration = trial.mujoco.MjModel.from_xml_path(str(study/'calibration.xml'))
        admission = json.loads((reference/'admission.json').read_text())
        if admission['scene_sha256'] != trial.sha(study/'scene.xml'):
            raise ValueError('Reference model binding mismatch')
        for name, digest in admission['files'].items():
            if trial.sha(reference/name) != digest:
                raise ValueError('Changed reference: '+name)
        print(json.dumps(dict(package_valid=True, model_nq=model.nq, model_nv=model.nv,
                              model_nu=model.nu, calibration_nu=calibration.nu,
                              runtime_source=str(source/'floating_plate_trial.py'),
                              library_source=scene.__file__, physical_admission=False), indent=2))
        return 0
    result = trial.run(SimpleNamespace(study=study, name=args.name, reference=reference,
        calibration=str(study/'calibration.xml'), checkpoint=checkpoint, moving_humans=True,
        max_duration=args.max_duration))
    return 0 if result['passed'] else 2


if __name__ == '__main__':
    raise SystemExit(main())
