# Wrist alignment and a floating-base reach

This experimental G1 adapter frees the pelvis and uses existing joint motors to
maintain double support. A 13-second free reach and return passed the declared
balance, position-tracking and contact checks, and replayed exactly. **Palm-frame
accuracy still needs repair: the measured pregrasp orientation error is 17.64°.**
This is not a pickup, loaded-balance, walking or complete H1-03 result.

[Watch the recording](media/floating_reach.mp4) ·
[Reports and attempt history](../examples/floating_reach_v1/)

## What changed

The earlier isolated palm-flip diagnostic tested axial roll alone. Its rejection
did not establish that all three wrist joints were inadequate. The shared
`fit_pose_frame` now accepts per-joint posture and continuity weights. A comfortable
upper-arm reference with weaker wrist regularization can preserve the grasp frame
without forcing a large shoulder-yaw movement. All real joint limits remain active.
For the same pregrasp frame, fixed-base geometry reduces shoulder yaw from 103.8°
to 15.2°; the floating reference uses 5.2°. These are IK results, not grasp success.

The original dining robot has a fixed pelvis and body gravity compensation. The
separate floating variant removes both. It preserves masses, inertias, contact
friction and actuator effort limits. A small quadratic-program controller tracks
joint position, velocity and acceleration, COM and pelvis orientation. Its equality
constraints include the six unactuated base dynamics equations and stationary feet;
inequalities bound motor torques, unilateral foot forces and friction. It writes
only motor commands. There is no root actuator, elastic band, support wrench,
task-object weld or runtime pose overwrite.

This is an original, limited CPU controller, not a downloaded walking policy.
Research references include NVIDIA's [GR00T whole-body control](https://github.com/NVlabs/GR00T-WholeBodyControl)
and [Unitree's MuJoCo simulator](https://github.com/unitreerobotics/unitree_mujoco).
Their software/policies were not used to generate this recording. The dynamics
formulation follows [MuJoCo's equations of motion](https://mujoco.readthedocs.io/en/3.3.7/computation/index.html).

## Evidence and limits

| Check | Measured result | Declared criterion |
|---|---:|---:|
| Maximum hand-position tracking error | 1.46 cm | ≤ 2.5 cm |
| Maximum foot slip | 0.052 mm | ≤ 15 mm |
| Minimum left/right foot load after settling | 175.8 / 151.0 N | ≥ 20 N each |
| Minimum horizontal COM support margin | 6.03 cm | ≥ 0.5 cm |
| Maximum pelvis tilt | 1.19° | ≤ 10° |
| Unexpected robot contact above the 1 N audit threshold | 0 | 0 |
| Issued-command replay error | 0 | ≤ 1e-10 |

Measured shoulder yaw peaks at 3.81°, upper-arm elevation at 50.48°, and geometric
elbow bend stays above 45.95°. The pelvis turns 5.29° and shifts at most 1.61 cm in
X. The planned pelvis turn was 8°: the distinction matters. All issued torques stay
within the original caps. A soft joint-limit excess of 0.000181 rad occurs at the
right pinky; it is recorded, not clipped out of the data.

The wrist approaches its roll limit in the geometric reference. At the measured
pregrasp, position error is 8.67 mm but orientation error is 17.64°. The study's
original balance/reach gate did not include orientation admission. Do not turn
its pass into a grasp-ready label. Before pickup, repair and validate the actual
hand frame, finger contacts, loaded balance and moving-human clearance.

The study used three physical attempts: standing passed; position-only reach
failed at 2.84 cm hand error; feedforward reach passed at 1.46 cm. All failures are
retained. No fourth physical trial was run. The new reset crouches the knees and
starts 3 cm farther from the table; the original crouched pose intersected the
table edge. It is not a matched-reset comparison with the anchored episode.
The diners are held at an observed snapshot for this isolated test. Food placement
is corrected only on collision-disabled decoration during rendering. Playback is
1× with whole-body and arm views. On 2026-11-28, the user preferred this grasp
pose over the earlier versions. Preserve this shoulder/elbow configuration during
local alignment repairs. Whole-motion acceptance and physical grasp validation
remain pending; see [the scoped feedback](../examples/floating_reach_v1/review_feedback.json).

## Reproduce a geometry proposal and run a bounded study

Install the optional QP dependency and bootstrap the assets first:

```bash
pip install -e '.[balance]' -r requirements-tested.txt
python scripts/bootstrap.py
python scripts/fetch_motion_comparison.py
./scripts/run.sh scripts/prepare_floating_reach.py \
  demonstrations/motion_design_comparison_v1 experiments/float_NEW --budget 3
./scripts/run.sh scripts/design_floating_reach.py \
  experiments/float_NEW experiments/float_NEW experiments/float_NEW/design
./scripts/run.sh scripts/floating_reach_probe.py experiments/float_NEW reach \
  --reference experiments/float_NEW/design/reference.npz --duration 13
./scripts/run.sh scripts/replay_floating_reach.py experiments/float_NEW reach \
  --checkpoint-time 3
MUJOCO_GL=egl ./scripts/run.sh scripts/render_floating_reach.py \
  experiments/float_NEW reach evaluations/float_NEW
```

Rendering requires `ffmpeg` on PATH or `FFMPEG_BINARY`. The preparer reproduces the
tested initial qpos, qvel and human snapshot exactly; the design command reproduces
the reference NPZ byte for byte. The probe requires a passing, hash-bound geometry
report before spending a trial. The published controller has extra input guards;
its torque output matches the archived controller on the sampled recorded states.
Standing without a reach reference is available by omitting `--reference`.

## Adjust from current state

The torque controller observes the current state every 10 ms. Feedforward supplies
planned velocity/acceleration; feedback corrects measured error continuously.
An offline repair should also start from measured state rather than recreate the
entire plan. Replay can export a full `mjSTATE_INTEGRATION` checkpoint at the faulty
segment, including velocity, actuator state, solver state and external actor inputs.

```bash
./scripts/run.sh scripts/readjust_floating_reach.py experiments/float_NEW \
  experiments/float_NEW/design/reference.npz \
  experiments/float_NEW/reach/checkpoint_00300.npz \
  experiments/float_NEW/local_repair --blend-s 1
```

This crops the reference at the checkpoint, matches measured position/velocity with
a short correction, and retains the original goal and every sample beyond the
blend interval. Quaternion differences use tangent coordinates. It is an offline
proposal: geometry and physical admission are deliberately false until the repaired
sweep and joins are checked against current scene/human states. It does not solve
large changes, contacts or the remaining orientation-control error automatically.
The packaged probe currently starts studies from reset; physical suffix execution
needs a checkpoint-aware task adapter. Do not substitute qpos-only reconstruction.

Local repair proposals are separate from spending another physical trial. A changed
free-base model cannot reuse an anchored model's integration checkpoint. Existing
anchored task controllers and verified examples remain pinned.
