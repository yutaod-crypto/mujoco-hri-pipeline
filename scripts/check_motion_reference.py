"""Check actual timed samples for any MuJoCo model, before/after local repair.

Joint limits are supplied by the adapter, never guessed from a particular task.
Passing this screen is not collision, physical-success or naturalness admission.
"""
import argparse
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np

from hri_benchmark.motion_reference import reference_rate_check


def check(model_path, reference_path, limits):
    model = mujoco.MjModel.from_xml_path(str(model_path))
    dofs = {}
    for name, values in limits.items():
        joint = model.joint(name)
        width = {int(mujoco.mjtJoint.mjJNT_FREE): 6,
                 int(mujoco.mjtJoint.mjJNT_BALL): 3}.get(int(model.jnt_type[joint.id]), 1)
        rates = np.asarray(values, float).reshape(-1)
        if len(rates) != width:
            raise ValueError(f'{name}: declare {width} tangent-coordinate rate limits')
        dofs.update({int(joint.dofadr[0])+i: float(v) for i, v in enumerate(rates)})
    with np.load(reference_path, allow_pickle=False) as reference:
        result = reference_rate_check(model, reference['time'], reference['qpos'], dofs)
    result.update(physical_admission=False, joint_rate_limits=limits,
                  model_sha256=hashlib.sha256(Path(model_path).read_bytes()).hexdigest(),
                  reference_sha256=hashlib.sha256(Path(reference_path).read_bytes()).hexdigest())
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True, type=Path)
    parser.add_argument('--reference', required=True, type=Path)
    parser.add_argument('--limits', required=True, type=Path,
                        help='JSON mapping joint names to scalar or per-DOF rates (m/s, rad/s)')
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Use a new report path to retain earlier evidence')
    result = check(args.model, args.reference, json.loads(args.limits.read_text()))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result['passed'] else 2)
