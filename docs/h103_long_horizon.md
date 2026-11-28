# Longer H1-03 clearing task

> Research/development notes retained for technical context. Historical selections and study paths below are not the public release inventory. Use [current capabilities](capabilities.md), [controllers](controllers.md) and [data](data.md) for supported examples and commands.

The [versioned task](../tasks/h103_long_horizon_v1.json) extends H1-03 into eight
ordered subtasks in one continuous scene. Its evaluator and actuator admission
wrapper are implemented. A complete cup-and-two-plate robot policy and physical
human return are **not yet verified or composed**. The main review now shows the verified harder waiting-and-collection plate
component. The earlier baseline and both rejected proposals remain archived.

| Subtask | Required observed result |
|---|---|
| Survey | Read current objects, protected dishes, human geometry and proposed paths. |
| Collect cup | Clear path, right-hand opposing grip, sustained unsupported lift, stable cart support, release. |
| Collect first plate | Clear path, left-hand retained lift, shared support and receiver load, right-only retention, cart placement and release. |
| Reobserve | Acquire a fresh scene sample after the first plate placement. |
| Wait for human return | Human contact moves the later plate at least 4 cm into the declared return region; human releases it and the plate settles on the table. |
| Collect second plate | Repeat observed path clearance and the complete bimanual collection checks for the later plate. |
| Verify cart | All three collected objects remain stable in their cart goals; active tableware remains undisturbed. |
| Retreat | Both hands remain released and actual robot collision bounds clear the collection workspace. |

The 180-second limit is a timeout, not a target duration. Subtasks advance from
physical evidence. There are no inserted sleeps to make the episode longer.
Clearance needs 300 ms of continuous current observations; lift, shared load and
receiver-only retention each need 150 ms. These checks can overlap motion.
Thresholds are local engineering choices, not clinical safety limits.

## Actual obstruction and observed waiting

The old pickup-region occupancy check did not establish that the robot's actual
approach would hit a diner. The original frozen-human path probe found no such
intersection. The new pose places the second diner's right forearm across the
planned left-arm approach. Holding that human pose while sampling the proposed
robot path produces 379 intersecting contact samples, with a maximum penetration
of 21.15 mm. This is a **geometry ablation**, not an unsafe physical rollout.
See the counterfactual (development reference; not distributed).

`SweptHumanClearance` compiles conservative bounds for the complete robot and
carried object over the proposed approach. At each 50 Hz observation it compares
those bounds with the current human collision meshes and held utensils. It
combines that result with the local pickup-region observation. The entry gate
requires uninterrupted clearance and revokes permission immediately on blockage,
a missing sample, a stale timestamp or time reversal. It cannot use the human's
future action schedule. A missing screened path never authorizes motion.

The verified plate component first moves the diner's fork away from the robot's
waiting hand, raises the hand, then withdraws. Its combined gate first allows
entry at 17.96 s in both the sampled study and the recorded physical execution. That timestamp is a measured result, **not
hardcoded into the controller**. The candidate is screened against the measured
settled robot posture as well as the planned robot path. Sampling and conservative
bounds do not certify continuous clearance, a stopping distance, or recovery from
a human entering during motion. The component controller rejects observed
re-entry during approach rather than inventing a recovery trajectory.

## Implemented interface

- `src/hri_benchmark/clearing_task.py`: ordered, policy-independent evidence monitor.
- `src/hri_benchmark/clearing_observation.py`: measured object poses, velocities,
  per-finger normals, vertical hand loads, summed fixture support, human contact,
  protected-object displacement, current path access and geometric retreat.
- `ClearingSession`: one environment and clock, substep contact audit, current
  observations, task progress, admission and issued-action records. Repeated reads
  at the same time do not advance the evaluator.
- `src/hri_benchmark/swept_workspace.py`: proposed whole-robot/object path versus
  current human/utensil collision geometry; compilation uses scratch state only.

A policy supplies a separate screened path for each target and normal actuator
commands. Attach an observer to an existing `SharedDiningEnv`:

```python
session = ClearingSession(env, definition, paths={
    "returned_cup": screened_cup_path,
    "returned_plate": screened_first_plate_path,
    "later_plate": screened_later_plate_path,
})
observation = session.observe()
observation, action_record = session.step(policy(observation))
```

The symbols above are required policy inputs, not supplied full-task trajectories.
The plate component's original path cannot be blindly reused for the smaller
purple plate or a different initial pose. Retarget each object-relative grasp,
screen the transition from the preceding stage's actual terminal state, then
forecast and replay the entire sequence without resets between subtasks.
The human's later-plate push also needs a bounded, contact-verified action. The
attached dining forks are incidental props and cannot provide that task-relevant
push. The attempted left/right human-return fits are archived diagnostics, not
working human-return controllers.

To exercise the implemented interface with all targets initially on the table:

```bash
MUJOCO_GL=egl ./scripts/run.sh scripts/h103_long_task.py inspect evaluations/my_long_task_interface
```

This runs a one-second admission diagnostic with no supplied cup path: commands
must be held, the clock must advance and no task success can be reported. It does
not run the complete task. See the saved
interface evidence (development reference; not distributed).

## Evidence and limits

The bounded study used **three physical proposals, one passing harder-case
execution**. The user explicitly authorized the third proposal after two failures:

1. The initial withdrawal brushed the blue plate with a human fingertip at
   11.108 s while the robot waited.
2. The upward withdrawal brought an attached fork into the robot's waiting right
   index finger at 10.982 s. The first admission check had omitted utensils from
   the waiting-robot collision category.
3. The repaired withdrawal passed the complete one-plate component in **50.90 s**.
   The robot held its waiting commands until **17.96 s**, following 300 ms of
   continuously observed clearance. It then picked up with the left hand,
   transferred load to the right, placed the plate on the cart and withdrew.

The passing run has 2,545 issued controls and 50,900 physics contact records.
All 11 physical checks pass, with no forbidden contact events and peak summed
plate-contact load on one hand of 13.05 N. Independent analysis recomputes the
entry gate from saved actual human/robot geometry and verifies sustained left
retention, shared load, right-only carry and final cart support. The current path
access is included in every agent oracle observation; future human motion is not.
Both arms of both diners pass the recorded anatomical, rate and mesh-clearance
checks. Fresh issued-control replay matches the recorded state exactly.

The [selected recording](../review.html#h103-bimanual)
shows the entire wait at simulation speed, with separate pickup, takeover and
cart chapters. Head and both wrist cameras have synchronized 10 Hz RGB, metric
depth, segmentation and calibration. See the
[independent coordination audit](../demonstrations/h103_obstructed_plate_v3/coordination_audit.json),
[recorded human audit](../demonstrations/h103_obstructed_plate_v3/dining_motion_report.json),
[replay](../demonstrations/h103_obstructed_plate_v3/replay_report.json), and
[data checks](../demonstrations/h103_obstructed_plate_v3/data_quality.json).

This remains an isolated plate component: the cup starts on the cart, and there
is no later human plate return or second collection batch. The original 38.92 s
baseline remains archived with its original sources and hashes. The frozen
candidate manifest describes the pre-approval state; the separate
outcome (development reference; not distributed) records
the authorized execution and verification without rewriting that history.
Blocked/withdrawn snapshots (development reference; not distributed)
are still geometry-only views of the all-items-on-table scene, not a full-task run.

The task monitor rejects pre-staged cart items, out-of-order contact, one-frame
retention, shared contact without receiver load, location-only "human return",
and completion without retreat. A synthetic evaluator trace verifies the complete
ordering in tests; it is never exported as a physical demonstration. The contact
adapter has a real MuJoCo regression with 128 individually small support contacts,
so summing distributed cup support is tested explicitly.

Human collision geometry and contact forces are available, but the people remain
kinematic. A force is not tissue pressure or an injury estimate. Planned arm
anatomy/rate checks and actual recorded-motion audits are separate. Static seated
pelvis/thigh/cushion fit and population-wide naturalness are not certified by the
arm audit. Future data collection still requires a complete same-clock physical
run, all contact/motion audits, fresh issued-control replay and three-camera export.
