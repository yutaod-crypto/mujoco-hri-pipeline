# Reusable arm planning commands

Use the same arm planner for free reaching, empty-hand withdrawal and isolated
palm rotation in different tasks. Task adapters choose the object-relative grasp,
compatible arm reference and nearby rest pose. They do not invent a new joint
interpolation for every plate, fork or cup. The shared implementation is
[`arm_planning.py`](../src/hri_benchmark/arm_planning.py) and
[`joint_roles.py`](../src/hri_benchmark/joint_roles.py).

This is an experimental proposal API for seven bounded shoulder/elbow/wrist hinge
joints. It is not a general manipulation or whole-body controller. The selected
posture and timing are engineering priors, not fitted human motion. Human visual
acceptance remains a separate step. Read the
[human-motion rationale](motion_design.md) before choosing a reference.

The current priority is the shoulder/elbow route: avoid excessive extension,
outward swings and contorted upper-arm poses. Wrist rotation and bending remain
available for grasp alignment. More wrist use is not, by itself, a rejected motion.
The shared solver has no extra wrist-minimization penalty; task-specific wrist
bounds should reflect actual limits and clearance needs rather than force an
awkward compensating shoulder/elbow pose.

## Run the shared commands

From an installed, bootstrapped clone:

```bash
./scripts/run.sh scripts/arm_motion.py plan examples/arm_requests/reach.json --output experiments/reach_proposal
./scripts/run.sh scripts/arm_motion.py plan examples/arm_requests/retreat.json --output experiments/retreat_proposal
./scripts/run.sh scripts/arm_motion.py plan examples/arm_requests/palm_flip.json --output experiments/flip_proposal
./scripts/run.sh scripts/arm_motion.py sample experiments/reach_proposal/plan.json --time 1.0
```

The three shipped requests use a small synthetic arm for checking the API. They are
not G1 manipulation demonstrations. Each proposal writes `request.json`, `plan.json`
and `report.json` into a new directory. Exit code 0 means the sampled geometry and
posture checks passed; 2 means rejection. Invalid requests fail before planning.
Existing output directories are never overwritten. Model paths are resolved relative
to the original request file; retain that request and model together for reruns.

`sample` returns named arm and finger **position targets**. A task controller must
apply these through its actuators and hand controller. It must never copy planned
joint positions into live simulator state. Sampling alone does not authorize motion.

## Request contract

Copy [reach.json](../examples/arm_requests/reach.json) and supply:

| Field | Meaning |
|---|---|
| `model` | MuJoCo XML path, relative to the request file or absolute |
| `arm.joints` | Explicit model joint names for the seven roles: shoulder pitch/roll/yaw, elbow, wrist roll/pitch/yaw |
| `arm.frames` | Body frames for palm, shoulder, elbow, wrist and torso; calibrate these for the robot |
| `start_joints_rad` | Measured starting arm posture in that role order |
| `scene_state` | Optional snapshot containing `qpos`, `mocap_pos`, `mocap_quat`; otherwise the model reset state is used |
| `scene_joints_rad` | Optional bounded hinge overrides for other arm/torso configuration; the selected arm start takes precedence |
| `goal` | Either `joints_rad`, or `position_world_m` plus `quaternion_wxyz` for the palm frame |
| `reference_provenance` | Where the selected posture came from, including whether it is an engineering reference or retargeted demonstration |
| `posture_reference_rad`, `active_joint_roles` | Required for a Cartesian goal; IK freezes every unselected arm joint |
| `posture_weights`, `continuity_weights` | Optional nonnegative seven-element weights in joint-role order; defaults are all ones. A smaller wrist weight permits alignment without pulling the upper arm toward an awkward reference. These are soft costs, not joint-limit overrides. |
| `posture_limits` | Minimum geometric elbow bend, maximum upper-arm elevation, optional `maximum_wrist_bend_deg` and maximum outward elbow offset in torso coordinates |
| `collision_screen` | Explicit `moving_geoms`/`obstacle_geoms`, or `moving_bodies`/`obstacle_bodies` for unnamed collision geoms; body lists select direct bodies, not descendants |
| `collision_screen.moving_subtrees`, `obstacle_subtrees` | Optional body roots selecting all collision-enabled descendants, including inactive fingers and attached tools |
| `finger_preshape` | Optional mapping from finger joint name to `[start, end]` radians |
| `lowered_pose` | Optional measured lowering contract: `maximum_height_m`, `minimum_drop_m`, optional fixed `upward_axis` and `height_origin` (world Z and origin by default). A failed height/descent check rejects the proposal. |
| `maximum_joint_speed_rad_s`, `samples` | Sampled timing target and path resolution (3–1001 samples) |

Use `arm.outward_axis_torso` as a unit vector when bounding outward elbow travel.
`collision_screen.minimum_clearance_m` adds a nonnegative static clearance margin.
Distance queries check every declared pair even if dynamics collision masks would
skip it. Mesh distance uses MuJoCo's collision representation, including convex
mesh hulls; it does not recover a concave rendered surface or soft tissue.

## What the planner does

For a **reach**, choose the final shoulder/elbow configuration before aligning the
hand. The current small reference moves the shoulder continuously, retains elbow
flexion longer using a quadratic progress curve, and overlaps wrist alignment
after 20% path progress. `alignment_start_fraction` is configurable. No extra hold
is inserted between those joint groups. The geometric elbow and elevation checks
can reject the resulting route; they do not establish anatomical naturalness.

For a **retreat**, choose a nearby lowered empty-hand pose. The reference reverses
the free reach so elbow retraction occurs earlier while lowering. It still needs
a new clearance check; a previously clear outward path may now be occupied.
When lowering is part of the task, supply `lowered_pose` so the same CLI checks
actual palm displacement and endpoint height. A pose name or elbow encoder sign
does not establish that the hand descended. Keep the frame fixed across the move.

For a **palm flip**, provide only `goal.quaternion_wxyz`. The solver attempts axial
wrist roll inside its real joint range while all other arm joints stay exactly
fixed. It rejects a frame that also needs translation or other rotations. Recruiting
additional joints requires an explicit new request and reason, not silent fallback.

For Cartesian reach goals, shared IK fits the full palm frame near the supplied
posture with continuity regularization. It returns position/orientation errors and
the active/frozen joint indices. The endpoint solve is not an obstacle-aware global
search. A rejected path needs a different compatible reference or explicit route.

All proposals use smooth quintic time progress with sampled joint interpolation.
Duration includes the commanded finger preshape as well as the arm. It is a sampled
speed estimate, not continuous velocity/acceleration certification. Test actual
controller tracking, rates, joins and contacts in physics.

## Integrate a task adapter

```python
from hri_benchmark.arm_planning import plan_arm, sample_joint_plan

plan, evidence = plan_arm(request, request_directory)
if not evidence['geometry_candidate_passed']:
    save_rejection(evidence)  # adapter-owned logging and bounded redesign
else:
    # Adapter-owned: complete sweep, human clearance and hand firmware checks.
    admission = validate_in_task(plan)
    if admission.passed and observed_path_is_clear():
        targets = sample_joint_plan(plan, phase_elapsed_seconds)
        controller.set_targets(targets)  # actuator commands, not qpos writes
```

The adapter-owned functions above illustrate the handoff; they are not supplied
by this module. Keep physical close/lift/transfer/release gates in the task's scripted
controller. Loaded-object transport is deliberately rejected by this free-arm API.
It needs object orientation, support and both-arm constraints. Torso or base changes
require a new task proposal and whole-body validation; this API does not walk.

`physical_admission` remains false in every output. Static snapshots do not predict
moving diners. Self-collision, W01 coupled firmware limits, all other robot joints,
held objects and the next phase join require the task's full admission. Preserve
observed waiting gates, checkpoint provenance, contact force logs, fresh command
replay and visual review before promoting new data.

## H1-03 uses the same code

```bash
python scripts/fetch_motion_comparison.py
./scripts/run.sh scripts/prepare_motion_comparison.py experiments/reach_inputs
./scripts/run.sh scripts/h103_design_reach.py experiments/reach_inputs experiments/plate_proposal
./scripts/run.sh scripts/arm_motion.py plan experiments/plate_proposal/arm_request.json --output experiments/plate_free_reach
```

The plate adapter uses shared posture-conditioned IK and shoulder/elbow transport.
It also emits `arm_request.json`: the generic command reproduces its left pregrasp
joint path and checks the arm and preshaped fingers against static room fixtures.
The study separately validates moving humans, contact actions and exact replay.
Neither command replaces the pinned verified plate controller.

For a new fork, cup or other task adapter, provide that task's measured initial state,
object/grasp frame, selected posture and collision partners through the same request.
Do not copy the plate's joint angles, timing or collision lists as universal defaults.
The existing released fork/cup controllers have not been migrated or revalidated
with this planner. [Current G1 pickup evidence](../examples/reach_planning_v1/)
covers one nominal local continuation, not cross-task manipulation success.

Use the [shared manipulation and repair tools](manipulation_pipeline.md) for measured
object-to-effector frames, actual sample timing, full-hand subtree checks and local
position/velocity repair. These components have no H1-03 task or G1 name dependency.
