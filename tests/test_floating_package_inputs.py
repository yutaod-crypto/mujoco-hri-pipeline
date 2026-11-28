import hashlib
import importlib.util
from pathlib import Path
import pytest

spec = importlib.util.spec_from_file_location('run_floating_plate',
    Path(__file__).resolve().parents[1]/'scripts/run_floating_plate.py')
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


def test_resume_rejects_changed_human_or_reset_assumptions(tmp_path):
    names = ('scene.xml', 'calibration.xml', 'initial_standing.npz',
             'baseline_plan.json', 'baseline_scene.json')
    for name in names:
        (tmp_path/name).write_bytes(b'original')
    ledger = dict(inputs_sha256={name:hashlib.sha256(b'original').hexdigest() for name in names})
    runner.validate_study(tmp_path, ledger)
    for name in ('baseline_scene.json', 'initial_standing.npz'):
        (tmp_path/name).write_bytes(b'changed')
        with pytest.raises(ValueError, match='Changed study input'):
            runner.validate_study(tmp_path, ledger)
        (tmp_path/name).write_bytes(b'original')
    with pytest.raises(ValueError, match='this prepared study'):
        runner.validate_study(tmp_path, ledger, tmp_path/'different_study'/'trial'/'state.npz')


def test_missing_fingerprints_cannot_silently_resume(tmp_path):
    with pytest.raises(ValueError, match='fingerprints are missing'):
        runner.validate_study(tmp_path, {})
