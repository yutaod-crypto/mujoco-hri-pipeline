"""Offline local repairs for floating references; never write a running state."""
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def bind_reference(study, reference):
    study = Path(study)
    return dict(scene_sha256=sha(study/'scene.xml'),
                initial_sha256=sha(study/'initial_standing.npz'), reference_sha256=sha(reference))


def require_reference(study, reference, duration):
    """Check a geometry certificate before spending a physical attempt."""
    if not np.isfinite(duration) or duration <= .3:
        raise ValueError('Finite duration longer than support settling required')
    if reference is None:
        return
    reference = Path(reference)
    report = json.loads((reference.parent/'report.json').read_text())
    if not report.get('geometry_passed') or report.get('bindings') != bind_reference(study, reference):
        raise ValueError('Missing, failed or stale geometry certificate')
    with np.load(reference) as f:
        time, q = f['time'], f['qpos']
        if (time.ndim != 1 or len(time)<3 or len(q)!=len(time) or
                not np.isfinite(time).all() or not np.isfinite(q).all() or
                np.any(np.diff(time)<=0) or time[0]>0 or time[-1]<duration-1e-9):
            raise ValueError('Finite reference must cover the requested duration')


# Backward-compatible imports for existing floating studies.
from .motion_reference import reanchor_suffix, reference_derivatives, reference_rate_check
