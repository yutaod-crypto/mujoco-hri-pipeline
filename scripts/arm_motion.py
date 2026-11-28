"""Plan task-independent free-arm motion; output is never physical admission."""
import argparse
import hashlib
import json
from pathlib import Path
from hri_benchmark.arm_planning import plan_arm, sample_joint_plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    plan = commands.add_parser('plan')
    plan.add_argument('request', type=Path)
    plan.add_argument('--output', type=Path, required=True)
    sample = commands.add_parser('sample')
    sample.add_argument('plan', type=Path)
    sample.add_argument('--time', type=float, required=True)
    args = parser.parse_args()
    if args.command == 'sample':
        print(json.dumps(sample_joint_plan(json.loads(args.plan.read_text()), args.time), indent=2))
        return 0
    request = json.loads(args.request.read_text())
    if args.output.exists():
        parser.error('Use a new output directory to retain every proposal')
    result, report = plan_arm(request, args.request.resolve().parent)
    args.output.mkdir(parents=True)
    args.output.joinpath('request.json').write_text(json.dumps(request, indent=2))
    path = args.output/'plan.json'; path.write_text(json.dumps(result, indent=2))
    report['plan_sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
    args.output.joinpath('report.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    return 0 if report['geometry_candidate_passed'] else 2


if __name__ == '__main__':
    raise SystemExit(main())
