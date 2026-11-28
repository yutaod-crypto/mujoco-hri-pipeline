# Reusable manipulation and repair pipeline

The task adapter defines **what should happen**: object initial/goal poses, desired
support or owner, grasp regions, permitted contacts, human contribution and success
criteria. Shared tools handle **how to propose and check motion**. Do not copy the
plate's joint angles, finger presets, timeouts or numerical thresholds into other
tasks. A new task still needs physical validation; these tools are not a universal
manipulation policy.

## Shared tools and adapter responsibilities

| Stage | Reusable implementation | Inputs owned by each task |
|---|---|---|
| Arm motion design | `arm_motion.py`, `arm_planning.py`, `joint_roles.py` | Joint/body mapping, comfortable shoulder/elbow reference, palm goal, nearby rest pose |
| Object-to-effector frames | `object_frames.py` | Current object and hand/tool poses, desired object goal; any number of effectors |
| Timing and local joins | `motion_reference.py`, `check_motion_reference.py` | Timed full-model samples, measured position/velocity, selected DOF rate limits |
| Full-hand geometry | `arm_planning.py` subtree selection, `ConvexClearance` | Collision-enabled hand/arm/tool descendants, fixtures, other actors, clearance margin |
| Moving-human access | `SweptHumanClearance`, `HumanWorkspace`, `ClearanceGate` | Proposed occupied volume and current human state; no future schedule in policy inputs |
| Physical operation | Task's actuator/hand controller and evidence gates | Grip/support loads, payload limits, ownership transitions, placement tolerance |
| Object contact contract | `contact_contract.object_contact_violations` | Tracked object bodies and permitted partner geoms for each phase, including after release |
| Measured idle pose | `pose_contract.lowered_points` | Named points, fixed upward axis/origin, height and descent bounds; collision-free rest location chosen for this scene |
| Repair and admission | Compatible integration checkpoints, independent audits and issued-command replay | Frozen criteria, model/controller hashes, bounded attempt ledger |

The current shared arm planner handles free reach, empty-hand retreat and isolated
palm alignment. Loaded-object IK and motor control remain adapter-specific. The
floating G1 controller adds grounded whole-body control; it is not a walking policy.
For other robot/object names, pass explicit `tracked_body_ids` to
`SweptHumanClearance.compile_states`; its omitted-argument form preserves the
existing G1/dining adapter's selection. The supplied actors use the common
`human_` and `utensil_` collision-body naming convention.

## Plan from the object and measured grasp

After a stable grip forms, capture the **actual** object-to-effector transforms.
If that grip changes, remeasure them before rebuilding the affected placement or
transfer. Merely offsetting the robot joints does not correct a stale object frame.

```python
from hri_benchmark.object_frames import measured_grasp_frames, effector_targets

frames = measured_grasp_frames(model, data, object_body, effector_body_names)
targets = effector_targets(goal_position_world, goal_rotation_world, frames)
# targets maps each adapter-defined effector name to (position, rotation).
# Solve robot IK in scratch data; command actuators in the real simulation.
```

`effector_body_names` may name one gripper, two hands, or several supports. These
functions have no plate/G1/task names and never mutate physics. They preserve
measured rigid transforms; contact stability, finger configuration and reachability
still need checking. Release and withdrawal are separate contact states, so the
held-object transform should not constrain an already released hand.

## Check actual timed samples and repair locally

Create a limits JSON mapping model joint names to declared engineering rates. A
hinge uses rad/s, a slide m/s, a ball joint three angular rates, and a free joint
three linear followed by three angular rates. The NPZ contains `time` and full-model
`qpos`. Check before correction and again after it:

```bash
./scripts/run.sh scripts/check_motion_reference.py \
  --model SCENE.xml --reference SEGMENT.npz --limits RATE_LIMITS.json \
  --output evaluations/timing_before.json
```

The library functions `reanchor_suffix` and `reference_derivatives` in
`hri_benchmark.motion_reference` match measured position **and velocity**, retain
the original goal, and preserve the measured initial velocity when differentiating.
They return offline proposals, not physical checkpoints. Crop at the repair point,
screen the entire changed join/retreat, and restore a compatible integration
checkpoint once for the diagnostic trial. Changes to grasp geometry need new
object-frame targets before this joint correction.

## Include inactive fingers and the end of the action

In an arm request, `collision_screen.moving_subtrees` names body roots whose entire
collision-enabled descendants are checked. Use a whole hand/arm root to include
unused fingers and attached tools. `obstacle_subtrees` works the same way. Existing
`moving_bodies` and `obstacle_bodies` select direct bodies only. Supply the actual
other arm, humans, fixtures and held object as appropriate for the phase.

Keep a positive clearance allowance for tracking error. A fully open hand can hit
a fixture during release even when the closed grasp was clear. Choose a clear
released finger shape, move away from the fixture, then relax orientation and lower
the idle arm. Select this route from the current scene; do not force every task
through a fixed side-of-body rest pose. Sampled static geometry does not replace
continuous physical contact checks or moving-human access gates.

## What the failures changed

| Diagnosed failure | Shared lesson and executable check |
|---|---|
| Fast movement hidden inside a long phase, then a hold | Check actual sample intervals before/after rejoin; named-joint CLI rejects the spike |
| Unused fingertip or released finger hits a fixture | Select entire collision subtrees; validate approach, release and retreat shapes |
| New grip leaves the placed object tilted | Reconstruct measured object-to-effector frames and the unchanged object goal |
| Repair introduces the wrong initial braking | Preserve measured velocity in both position correction and differentiation |
| Short palm path still produces awkward shoulder/elbow motion | Design comfortable transport before IK; keep wrist adjustment available and review measured posture |
| Local repaired section passes, full sequence fails | Preserve the failure; admit only a continuous from-reset trial plus independent replay/audits |
| Robot finishes, but the released object strikes a fixture | Continue tracking object contacts through withdrawal; allow intended supports rather than every fixture |
| A preset labeled "lower arms" actually raises the hands | Check measured endpoint height and descent from the clearance state, rather than encoder values or phase names |

Tests cover a differently named arm, an otherwise omitted finger, arbitrary object
rotations, one and three effectors, anchored/free-joint timing and quaternion sign
equivalence. These establish reusable mathematical/geometry behavior, not successful
fork/cup manipulation with the new adapter. The existing released controllers remain
separate until explicitly migrated and revalidated.

Object collision checks must remain active after the hand opens. Supply tracked
body IDs and allowed partner geom IDs for the current phase to
`object_contact_violations`. A placement may permit its support surface while
rejecting nearby posts, other objects and human bodies. The helper has no robot or
task names and does not mutate physics. The task adapter selects permitted contacts
and force/penetration thresholds; do not inherit plate thresholds for unrelated
objects. After release, clear each hand from the object before a larger joint-space
lowering motion. Zero finger force at one instant does not establish that the
following withdrawal will remain clear.

## Verify the meaning of an idle pose

Choose a nearby collision-free rest region, then solve for a comfortable posture
and screen the route there. A full side-of-body pose may be blocked by a table;
a partial retreat can be valid when it meets the declared geometry and posture
goals. Joint-angle signs are not reliable evidence that a hand moves downward.

```python
from hri_benchmark.pose_contract import lowered_points

result = lowered_points(current_positions, clearance_positions,
    maximum_heights=height_bounds, minimum_drop=required_drop,
    upward_axis=scene_up, height_origin=reference_origin)
```

The `arm_motion.py plan` command also accepts a `lowered_pose` contract in its
request; a failed measured height/descent check rejects the proposal. See the
[arm request schema](arm_planning.md).

All point names, height bounds and the coordinate frame come from the adapter.
Keep the axis and origin fixed between the two measurements. This check works for
one arm or several effectors and does not require world Z to point upward. It
checks endpoint semantics only: continue physical collision, contact, balance and
joint/posture checks throughout withdrawal. The floating example also independently
recomputes final heights and geometric elbow bends during command replay.

## Apply this to another task

1. Write that task's initial/goal object state, support or owner transitions,
   permitted contacts, protected objects and human contribution. Decide which
   observations the agent gets. Future human schedules remain private.
2. Map the robot's joints, complete collision subtrees and effector frames. Supply
   comfortable transport/rest references and dimensional/rate limits appropriate
   to that robot, payload and scene.
3. Use the shared arm request API for free motion. For a rigid held object, measure
   grasp frames and compose its goal into effector targets. Sliding, deformable
   objects and changing contacts need a suitable task-specific contact model.
4. Implement measured transition gates in the adapter, execute through bounded
   actuators, and record the same clock, states, commands and physical evidence.
   Keep contact checks active through release and retreat.
5. Diagnose the earliest failed segment, preserve the unaffected path and goal,
   repair from compatible measured state, then validate the entire execution.
   Cache failures and their regression cases as well as successes.

For a cup, the adapter supplies its grasp and shelf/cart support. For a handover,
its contract instead requires receiver support before donor release. Neither task
inherits the plate's joint presets or force limits. These are integration examples,
not claims that the new floating controller has already passed those tasks.
Walking requires a locomotion controller and dynamic support validation; these
manipulation helpers do not turn an in-place floating model into a walking policy.
