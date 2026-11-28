# Scripted controllers and supported entrypoints

Run commands from the repository root after installation and bootstrap. The examples
use actuator commands, physical task objects and a shared simulation clock.

| Adapter | Robot controller | Human controller | Admission |
|---|---|---|---|
| `scripts/run_example.py fork` | Object-state grasp planning, arm IK and rate-limited hand commands; contact-gated release | Anatomical reach/hold and object-conditioned finger closure | Fresh execution, physics/human checks and command replay |
| `scripts/run_example.py cup` | Pinned `controllers/cup_verified.py`: pickup, rotated carry, placement, release and retreat | Scripted diners in `dining_env.py` | One physical trial and fresh replay; one component |
| `scripts/prepare_floating_plate.py` then `run_floating_plate.py` | Free-pelvis G1 whole-body inverse dynamics and bounded W01 servos; two-hand placement | Moving diners and observed clearance | One nominal full cycle, independent physical/human checks and command replay |
| `scripts/run_example.py plate` | Pinned `controllers/plate_verified/`: left pickup, shared support, right carry, torso turn and cart placement | Two diners plus observed path-clearance gate | Physical component report; independent audits and replay still required |

The pinned plate package contains its own runtime. The launcher selects it before
importing `hri_benchmark`; changes to the development controller do not silently alter
this baseline. It retains the wrist-heavy motion in the release video. The separate floating bimanual placement has its own admitted package; it does not
claim a right-only takeover or alter this pinned baseline. Newly generated runs are attempts, not automatically
accepted dataset entries.

For a newly generated plate episode, replace `demonstrations/plate_NEW` below with
the printed episode directory. Its scene already contains paths for your clone.

```bash
./scripts/run.sh scripts/verify_bimanual_replay.py demonstrations/plate_NEW
./scripts/run.sh scripts/verify_plate_coordination.py demonstrations/plate_NEW
./scripts/run.sh scripts/audit_dining_episode.py demonstrations/plate_NEW
```

Check each report's `passed` field, the physical component report, and the recorded
motion before adding the episode to a gallery. A replay verifies reproducibility;
it does not independently establish collision safety or naturalness. For downloaded
release episodes, use `scripts/replay_example.py ALIAS`, which additionally relocates
immutable asset paths without rewriting the archived evidence.

The head and wrists are camera mounts. Arm IK targets the end-effector while
finger presets/optimized joint targets shape the grasp; those presets alone do not
prove retention. Hand controllers bound commands, speed and effort. The plate
trajectory uses fitted joint paths with separate grasp and support gates. No learned
policy or external inference service is needed to execute these controllers.

Useful authoring tools:

- `scripts/arm_motion.py plan REQUEST --output OUT` and `sample PLAN --time SECONDS`:
  shared free-arm proposal API; [schema and controller handoff](arm_planning.md).
- `scripts/fork_example.py validate|plan|run|verify|review`: complete fork adapter.
- `scripts/h103_scene_preview.py`: reference-informed room/actor preview only.
- `scripts/collect_hri.py prepare|run|status CONFIG`: bounded fork reset collection.
- `scripts/hri_improve.py new|evaluate|report|replay`: small component experiments
  with frozen criteria and explicit budgets. Inspect `--help` for each subcommand.
- `src/hri_benchmark/checkpoints.py`: deterministic plate checkpoint SDK; see
  [checkpoint repairs](checkpoint_repairs.md).

Other scripts retain development utilities and rejected search approaches. They are
not a universal task API. In particular, the checkpoint CLI expects a separately
prepared study/runtime/admission ledger, and the old review builders are not the
public release gallery generator. Do not invoke them blindly against release data.

Experimental motion design and the paired local pickup use separate entrypoints:
`prepare_motion_comparison.py`, `h103_design_motion.py --phase left_ready:left`,
`fetch_motion_comparison.py` and `replay_motion_comparison.py`.
See [the design guide](motion_design.md) for their bounded scope and commands.
They do not replace `run_example.py plate` or the pinned verified runtime.

`h103_design_reach.py SOURCE OUTPUT` adds a small experimental shoulder/elbow
transport adapter with overlapping wrist alignment. The older
`h103_design_wrist_lead.py --timing early_roll` is retained for comparison.
`prepare_motion_comparison.py` provides the relocated scene/reset/grasp inputs.
Both outputs require fresh geometry admission and a physical trial limited to
`left_carry` entry; later transfer/withdrawal joins remain unverified.

The experimental `prepare_floating_reach.py`, `design_floating_reach.py`,
`floating_reach_probe.py`, `replay_floating_reach.py` and
`readjust_floating_reach.py` provide a separate G1 double-support study and local
reference-repair proposal. Install `.[balance]`. Read [its scope and commands](floating_reach.md):
this historical balance/reach study retains an orientation error. The new
[floating plate controller](floating_plate.md) adds a verified complete one-plate
cycle. Walking remains unimplemented; the original adapters stay anchored.

Shared [manipulation tools](manipulation_pipeline.md) add named-joint timing checks,
object-relative measured grasp frames and full-hand subtree selection. The G1
`replan_floating_placement.py` adapter uses these libraries for local placement
repair; other tasks supply their own frames, IK, contacts and goal conditions.
