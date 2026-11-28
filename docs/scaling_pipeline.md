# Scaling the HRI collection pipeline

> Research/development notes retained for technical context. Historical selections and study paths below are not the public release inventory. Use [current capabilities](capabilities.md), [controllers](controllers.md) and [data](data.md) for supported examples and commands.

The current pipeline is a useful **verified seed demonstration and collection
adapter**. It is not yet a general HRI task engine. Its executable scope is an
anchored G1/W01 delivering a fork from horizontal utensil rests to a known,
scripted, anatomically constrained human receiver. The manual describes 32
candidate workflows, not 32 implemented tasks.

## Implemented collection layer

`scripts/collect_hri.py` adds explicit or seeded uniform XY/yaw reset sampling,
immutable per-case definitions, bounded planner attempts, isolated simulator
processes, resumable status, evidence checks and a summary retaining failures.
The default pilot has three development cases: nominal, +3 mm object X, and +2°
object yaw. These are regression perturbations, not broad workspace diversity.
`fork_reset_boundary.json` separately probes +20 mm X and +15° yaw, with the same
one-forecast-per-case budget. Two larger points still do not map an operating envelope.

```bash
./scripts/run.sh scripts/collect_hri.py prepare configs/collection/fork_reset_pilot.json
./scripts/run.sh scripts/collect_hri.py run configs/collection/fork_reset_pilot.json --workers 2
./scripts/run.sh scripts/collect_hri.py status configs/collection/fork_reset_pilot.json
```

Repeat `run` to resume. Completed jobs recheck evidence without simulation; failed
jobs remain failed unless `--retry-failed` is explicit. Retries append attempt
folders and retain prior logs/results. Interrupted workers have process identity
checks to avoid starting duplicate simulators. Changed inputs or controller,
collector or audit code require a new collection ID. The collector does not select
or rebuild the shared review page.

Each case follows:

```text
requested reset and goal → object-relative grasp/receiver proposals
→ geometric screening → bounded complete physics forecasts + audits
→ bound plan → fresh execution + replay + independent audits
→ admitted state/action episode → optional camera/preview export
```

A forecast alone never counts as collected execution. Admission checks definition
identity, physical and human-motion predicates, artifact hashes, exact replay and
agreement with the selected deterministic forecast. Every sampled reset remains
in the summary denominator, including unreachable and physically failed cases.
Requested and observed initial object poses are stored separately.

The all-attempt reset gallery is generated separately from the successful motion
review, using the saved initial object/rest geometry at identical world bounds:

```bash
./scripts/run.sh scripts/collection_report.py collections/fork_reset_pilot_v1
```

The default run skips image exports. `accepted.cameras_exported: false` explicitly
marks state/action-only data. `--render` exports views for **new** jobs; it does not
add views to already completed cases. To export an existing accepted execution,
use `fork_example.py verify demonstrations/EPISODE --no-review`; this currently
repeats replay/audits before rendering. A separate render queue is a future
throughput optimization. The three robot sensor mounts remain unchanged.

All pilot cases are `development`. The collector rejects an identical configured
reset group crossing split labels. This is a basic guard, not sufficient held-out
design: near-neighbor poses, source motion clips, body identities, object assets
and behavior families also need group-level separation before a benchmark release.
No frame-level random train/test split is appropriate.

A larger sampling config can use:

```json
"sampling": {
  "method": "uniform",
  "count": 100,
  "x_m": [-0.03, 0.03],
  "y_m": [-0.02, 0.02],
  "yaw_degrees": [-15, 15]
}
```

These are example **requested bounds**, not a validated operating envelope. Change
the collection ID, declare its split, and measure geometric and physical coverage.
The sampler supports horizontal XY/yaw variation only; it does not claim different
support heights, arbitrary tilted resets, clutter or new object shapes.

## Measured collection result — 2026-11-26

**5/5 declared development resets** produced independently verified fresh
executions under one physics proposal per case. Each admitted execution passes
10 physical/object-goal checks, 10 human-motion checks and exact fresh replay.
No controller retuning was performed between these resets.

| Requested reset change | Collection outcome | Simulation duration, s |
|---|---|---:|
| Nominal | succeeded | 23.78 |
| +3 mm X | succeeded | 23.74 |
| +2° yaw | succeeded | 23.72 |
| +20 mm X | succeeded | 23.16 |
| +15° yaw | succeeded | 23.76 |

Resuming the three-case pilot reused the same episode IDs and retained one attempt
per case. These local headless jobs averaged about 6.6 minutes per reset
for forecast, fresh execution, replay and audits, and about 75 MiB per admitted
execution, plus separate forecast artifacts. Concurrent load varied; this is not
a hardware throughput benchmark. All 123 regression tests and task-builder validation pass. These are
state/action/contact records; robot camera exports are pending. User visual
acceptance remains pending. Positive results at these few points do not validate
the full region between them, new bodies/actions or new object types.

- Small reset report (development reference; not distributed)
- Larger reset probes (development reference; not distributed)
- Machine-readable evidence and measurements (development reference; not distributed)

## First priority: reset robustness within one task

1. **Map the feasible region before volume.** Check workspace boundaries and joint
   combinations of X/Y/yaw. Separate impossible resets from feasible-but-failed
   executions; report both. Expand from the small regression cases to centimeters
   and useful yaw ranges only after measuring success over those regions. Keep
   fixtures, approach corridors and the human's receiving region in the model.
2. **Express grasps and goals in object coordinates.** The current adapter already
   retargets the calibrated palm pose and measures the actual object-to-hand
   transform after pickup. Extend its single calibrated grasp into several verified
   neck grasps with approach direction, aperture, finger contacts and retreat
   clearance. A new object needs its own affordances and grasp verification.
   The current pickup also contains a 0.3924 N gravity-feedforward term for the
   40 g fork. General manipulation must derive this from each object's mass and
   gravity and choose grip/force budgets from its contact geometry, rather than
   copying fork-specific force targets to packages or trays.
3. **Replace fragile transfer tuning with bounded feedback.** The faster nominal
   trajectory needed 6 mm rather than 5 mm of load yield. That sensitivity is a
   warning against treating a fixed yield distance as robust. The next controller
   change should regulate load transfer from measured human support, object slip
   and opposing contacts, with bounded motion, timeout and recovery. Keep the
   independent support thresholds; do not select a different threshold per reset.
4. **Plan the complete object transition.** From the measured initial object pose,
   select acquisition, carry, accessible human handle and final ownership goals.
   Screen grasp, transport, human reach, release and withdrawal together. Use
   current-state feedback to replan when the receiver changes readiness or the
   carried transform drifts. The current bounded drift response aborts; regrasp
   and supported put-down recovery remain unimplemented.
5. **Track coverage, not just episode count.** Plot requested, geometrically valid
   and successfully executed reset distributions separately. Record failure phase,
   clearance, forces/impulses, slip, motion rates, duration and idle intervals.
   Repeating an identical deterministic episode under different seed labels adds
   no physical diversity.

MimicGen demonstrates generation across new reset distributions from a small set
of demonstrations. Its object-relative reuse is useful design inspiration here;
we still need our explicit human readiness, contact, load transfer and failure
predicates. It is not installed as a drop-in G1/W01 HRI collector.
[Project and code](https://mimicgen.github.io/).

## Second priority: reusable task contracts and skills

The current `fork_example.py` deliberately accepts one phase ordering, and its
phase descriptions are documentation rather than executable task logic. Adding a
new JSON title does not implement a different task. Retain the shared recorder,
job runner and audit machinery, then introduce task adapters with these contracts:

| Layer | Required declaration / responsibility |
|---|---|
| Scene/reset | Object identities, geometry/materials, supports, feasible reset domain, articulated fixtures and actual reset measurements |
| Robot capability | Anchored manipulation or floating-base standing/walking; arms, hand skills, loads and limits |
| Human actor | Body/skeleton profile, anatomical bounds, behavior family, event-conditioned policy and private seed |
| Task graph | Preconditions, action/skill, observed completion evidence, allowed contact, timeout, failure and recovery edges |
| Object goals | Support, containment, orientation, ownership and task-specific contact history, not only Cartesian waypoints |
| Evaluation | Task result, necessary human contribution, ordering, permitted/forbidden contact, force/impulse, stability and retreat |
| Collection | Sampler, split groups, fixed attempt budget, version/asset hashes, observations/actions and artifact references |

Reusable manipulation skills should include reach, preshape, close, verify grasp,
lift, transport, present, transfer load, release and retreat. Wait/yield/resume and
bounded recovery need explicit outcomes. Walking, balance and cooperative carrying
are separate skills with their own controllers; they cannot be implemented by
renaming the fork phases.

For human variation, keep both **body diversity and behavior diversity**. Sample
body dimensions and reachable receiving poses together, then rerun anatomical,
clearance and motion checks. Vary reaction delay, approach speed, readiness,
withdrawal, interruption and re-entry using observed events. A fixed-clock animation
is insufficient for a task whose outcome depends on human state. Store future actor
inputs for replay separately from agent observations.

## Benchmark validity before volume

The current teacher forecasts with a known receiver model. Keep that privileged
state-oracle track distinct from a policy that receives current state or robot
images but does not know the human's future behavior. More recordings of the same
schedule do not establish interactive reasoning.

For each new interaction, compare reactive control with a fixed-timing / ignore-human
baseline under the same reset, actor seed, action rate and attempt budget. Include
late readiness, a withdrawn hand, interrupted access, refusal to take the load and
re-entry where the task permits them. The expected outcome may be waiting, safe
withdrawal or a failed handover; do not force every actor variant to accept. Test
recovery explicitly. For shared-work tasks, verify the human and robot each made
the required contribution to the completed object state.

## Task rollout order from the 32-workflow manual

| Stage | Concrete target | Additional work before claiming collection support |
|---|---|---|
| A | Current fork delivery, many initial states | Grasp/transfer robustness map, explicit reset and failure coverage |
| B | Same fork task, varied people and behavior | Retargeted bodies, event-conditioned human policy variants, interruption/put-down/regrasp recovery |
| C | H1-01 shared counter replenishment | Moving reach/withdraw actor, destination occupancy, wait/yield/resume, collision prediction and an actual replenishment outcome |
| D | H3-07 jointly pack an order | Shared object/box inventory, human contribution checks, dependency graph and verified closure mechanism |
| E | H1-02 corridor delivery / H2-05 approach-and-receive | Floating-base G1 locomotion, loaded balance, foot contacts, navigation around moving humans and stable stance before handover |
| F | H3-01 carry/turn/place a panel together | Bimanual grips, compliant load-sharing human/robot control, object wrench coordination and dual-support release logic |

H4 tasks are a separate contact-service branch: the manual requires the mannequin
body to remain fixed **throughout each episode**, with posture changes only between
episodes. Each service task needs its own allowed contact regions, synthetic force
limits, coverage/completion and retreat rules. Do not reuse the fork's
zero-robot/human-contact rule for an intentional-contact task.

For walking, Unitree's RL Gym provides G1 policies and a MuJoCo sim-to-sim deployment
path. It is an integration starting point, not a validated policy for this scene's
W01 hands, payloads and human interaction. Add the actual masses/inertias, verify
standing and unloaded walking first, then loaded walking, stopping and manipulation.
Never translate an anchored base or play root poses and label that balanced walking.
[Unitree RL Gym](https://github.com/unitreerobotics/unitree_rl_gym).

A kinematic collision-active human is adequate for a declared geometric/reactive
baseline, with measured solver contacts. For load-sharing co-carry or credible
impact response, the human needs bounded actuation/compliance and dynamic response;
mocap bodies can inject effectively unlimited energy. Current mesh contact forces
are not calibrated injury or biomechanical estimates.

## Throughput and data format

The measured current nominal execution occupies about **1.5 GiB** with PNG/NumPy
camera arrays and previews; its headless forecast occupies about **76 MiB**. At
this layout, 1,000 similarly rendered executions would be roughly 1.5 TiB before
forecasts and failures. The project disk had about 38 GiB free at inspection.

Prioritize these optimizations after reset robustness:

- Keep simulation, evaluation, camera rendering and training export as separate
  stages. Reuse saved states for rendering, preserving the simulation clock.
- For large batches, add total disk reservations and an incremental job index.
  The present local runner checks startup headroom for its worker count; it does
  not reserve space for an entire requested dataset. Use bounded batches and
  measure actual bytes per modality before increasing the episode count.
- Use independent CPU MuJoCo processes initially. Cache immutable assets/model
  compilation where safe, and profile IK, collision queries, logging and rendering
  before changing simulation fidelity or evidence sampling rates.
- Export training data into chunked state/action tables and per-camera video,
  with lossless/chunked metric depth, segmentation and contact sidecars as needed.
  Keep original audited trajectories and provenance separate from derived training
  views. Record action timestamps, control/sensor rates, units, frames, joint names,
  missing-frame masks and camera intrinsics/extrinsics.
- Specify the action level before training export. Current `actions.json` records
  Cartesian palm pose, hand joint targets and the contact guard. In `trajectory.h5`,
  `ctrl_before_command` is the control value **before** the new action; it must not
  be mislabeled as the issued action at that timestamp. A low-level joint/torque
  policy needs an explicit issued-control stream and joint ordering. Walking adds
  base/leg commands and mode masks to the action contract.
- Current sensors are 5 Hz while actions are 50 Hz. Choose a target policy sensor
  rate explicitly; image-based reactive HRI may need a higher collection rate.
  Resampling saved states can produce synchronized observations, but duplicated
  images are not new sensor information. Keep future human commands out of policy
  inputs and label privileged state-oracle versus sensor-only tracks.
- Freeze evaluation distributions before collection. Retain an all-attempt index
  and derive successful demonstration subsets without changing the denominator.
  Report per-reset/behavior/body/task outcomes, not just retained-success counts.

LeRobotDataset v3 uses shared Parquet/video shards plus episode/task metadata and
streaming access. It is a sensible **training export target**, not a replacement
for this project's high-rate contact and replay evidence. No LeRobot export is
implemented by the new runner.
[Official dataset format](https://huggingface.co/docs/lerobot/lerobot-dataset-v3).

MJX/Warp offer batched accelerator simulation and rendering, but their APIs and
contact handling differ from the CPU path. Migrating this contact-sensitive task
requires checking supported model features and independently reproducing grip,
load transfer, body collision and force/impulse measurements. GPU throughput
numbers from other models are not a prediction for this model.
[Official MJX documentation](https://mujoco.readthedocs.io/en/stable/mjx.html).

The immediate milestone is a measured reset-success map with unchanged physical
criteria, followed by one moving-human shared-workspace task. Walking and
co-carrying should enter collection only after their separate capability gates pass.
