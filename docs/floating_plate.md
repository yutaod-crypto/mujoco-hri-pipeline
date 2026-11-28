# Floating-base plate collection

This adapter executes one complete plate cycle: observe the moving diners, wait for
measured clearance, pick up with the left hand, establish support with the right,
turn and place with both hands, release on the cart, and lower both arms. The robot
has a free pelvis, grounded feet and bounded joint motors. It does not walk.

It adds a bimanual placement strategy. Right-only carrying failed the unchanged
plate-tilt limit in development, so this strategy retains left-hand support until
the cart supports the plate. It is not evidence of a successful one-handed takeover,
or the complete cup-plus-two-plate-batches H1-03 task. Visual acceptance is pending.

## How the controller works

1. Define the initial plate pose, final cart support and object-relative hand frames.
   The geometric proposal contains future object poses for clearance and IK; execution
   never writes them into the simulator.
2. Establish comfortable shoulder/elbow transport, then align all three wrist joints
   within actual limits. Small pelvis/waist adjustments help the hands reach while
   both feet remain supported. Finger preshaping overlaps the approach.
3. Screen the full hands, including unused ring/pinky fingers, fixtures, human meshes
   and the carried plate. In this scene those unused fingers fold before lowering and
   reopen above the table. Native mesh-distance zeros are checked with conservative
   separating-axis bounds; ambiguous distance is not clearance evidence.
4. Run whole-body inverse dynamics at 100 Hz and bounded W01 motor servos at 1 kHz.
   The servo uses the original gains and effort caps. Measured finger contact wrenches
   inform load compensation through joint torques; they are not external object forces.
   There is no root actuator, gravity compensation, task-object weld or adhesion.
5. Drive humans and robot on one simulation clock. Entry uses current observed arm
   geometry against the robot's swept proposal. The policy does not read future human
   motion. Grasp, lift, shared support and cart release each require measured evidence.
6. At phase joins, adjust the local suffix to current position **and velocity**.
   Differentiation preserves that initial velocity too. Loaded fingers retain their
   calibrated target; empty fingers rejoin from their measured state. Screen the join,
   then clear the cart before lowering the arms. Release can finish when measured
   support and zero finger loads persist; it need not finish a redundant timer.

The reference is specific to this scene/reset. It is not a learned human motion
policy or a general planner for arbitrary object initial states. Shared libraries
provide joint-role IK, swept clearance, bounded hand servos, motor control and
checkpoint rejoining; task adapters must define frames, contacts and transition gates.

## Reproduce and inspect

Install `.[balance]`, the tested requirements, and run bootstrap. The package keeps
its reference and reset separate from the earlier anchored controller.

```bash
./scripts/run.sh scripts/prepare_floating_plate.py experiments/plate_NEW --budget 2
./scripts/run.sh scripts/run_floating_plate.py experiments/plate_NEW trial_01 --check
MUJOCO_GL=disable ./scripts/run.sh scripts/run_floating_plate.py experiments/plate_NEW trial_01
./scripts/run.sh scripts/replay_floating_plate.py experiments/plate_NEW trial_01
./scripts/run.sh scripts/audit_floating_humans.py experiments/plate_NEW trial_01
MUJOCO_GL=egl ./scripts/run.sh scripts/render_floating_plate.py \
  experiments/plate_NEW trial_01 evaluations/plate_NEW
```

A new run remains an attempt until its full physical result, independent contact
and human audits, and exact issued-command replay pass. Rendering requires audited
completion. The exporter prints and records its graphics renderer: hardware EGL
avoids the much slower software rasterizer when a GPU is available. Rendering
is separate from physics and does not change the recorded commands/states. Use
`render_floating_plate.py STUDY RUN EXPORT --review-only` to correct external
review views without regenerating mounted-camera data or rerunning physics; the
previous views are backed up outside the export directory.
The preparer checks package hashes and refuses to overwrite a study.
Use checkpoints for local repairs, but always run the repaired complete cycle once.
The launcher validates package hashes and imports the versioned runtime/library.
`floating_plate_trial.py` remains the development entrypoint; using it explicitly
opts into the current working-tree controller rather than the versioned package.
The public launcher fingerprints the scene, reset, calibration, grasp assumptions
and human configuration. Local continuation accepts checkpoints from the same
prepared study and pinned runtime only. The floating phase-boundary continuation
reinitializes local evidence windows and recomputes commands from measured state;
it is a repaired suffix, not an exact controller-state continuation. Fresh command
replay separately verifies the issued commands exactly. The older anchored
checkpoint SDK retains its own controller/evidence state and compatibility checks.

## Recorded ground truth

`trajectory.h5` contains 1 kHz pre-action state/control pairs, joint positions and
velocities, actual motor commands, both humans' mocap transforms, phase labels and
terminal robot/object state. Phase checkpoints contain complete integration state.
`physics.jsonl.gz` contains substep contact forces, support, plate pose, foot loads,
COM margin and slip. `observations.jsonl` contains measured object/hand/robot state
and the observed clearance decision, without a future human-motion schedule.

The rendering export includes a 1× whole-body/detail video and synchronized head,
left-wrist and right-wrist videos. At 5 Hz it supplies RGB, depth in metres,
segmentation IDs, camera intrinsics/extrinsics, geometry/body/joint mappings and
video-to-state indices. Decorative food is recentered in rendering only; that
collision-disabled presentation change is disclosed in the export metadata.

Humans use the bundled MakeHuman male/female meshes and scripted anatomical arm
models. Collision geometry supports per-body contact-force/impulse measurement.
Actors remain kinematic and collision hulls approximate the surface: force values
are simulator contact evidence, not soft-tissue or injury predictions. Incidental
human forks are attached, collision-enabled background props; the task plate is free.

Before correction and again after rejoining, `reference_rate_check` examines the
actual timed samples in MuJoCo tangent coordinates. The plate adapter declares a
3 rad/s arm-joint rate ceiling. A nominally 1.5-second insertion previously packed
its movement into the first 25 ms, producing a 13.55 rad/s reference and a large
rejoin overshoot. Reparameterizing the same endpoints over the intended duration
removes that spike and the subsequent unnecessary hold. This check supplements
motion design; it does not establish human naturalness or collision clearance.

The receiver approaches below the rim: lower the open fingers while still outside,
then move inward and close while returning to the grasp frame. Directly descending
into the rim displaced the plate and produced a downward receiver load. Moving an
already incorrect grip upward did not repair that contact geometry; that experimental
support adjustment stays disabled. The unchanged support-force gate must still pass.

For local placement changes, the task adapter uses shared measured grasp-frame
composition and position/velocity repair:

```bash
./scripts/run.sh scripts/replan_floating_placement.py STUDY CHECKPOINT.npz \
  --reference REFERENCE --output NEW_SUFFIX
./scripts/run.sh scripts/run_floating_plate.py STUDY repair_01 \
  --reference NEW_SUFFIX --checkpoint CHECKPOINT.npz
```

This command is specific to the G1 plate placement geometry. Its
`object_frames.py` and `motion_reference.py` components are task-independent; use
[the shared workflow](manipulation_pipeline.md) for other objects and robots.
The output is a geometric proposal requiring physical continuation and final
from-reset verification. It does not move the live plate to the planned goal.
Use a completed `dual_carry_checkpoint.npz` from the same prepared study for this
placement adapter. The suffix changes only future phases and retains the original
object goal. Do not use an approach checkpoint as if it already had a stable grip.
If geometry admission fails, inspect its report before spending a physical trial.

Rest poses are checked in Cartesian space: both palms must descend from the
clearance state and meet scene-specific height and elbow-bend bounds. In this
scene the left hand retreats to a low pose near the table edge, while the right
rests nearer the hip. A fully hanging left arm would collide with the table.
The shared `pose_contract.lowered_points` check supports arbitrary named effectors,
coordinate frames and bounds; these G1 endpoints are not universal rest presets.
