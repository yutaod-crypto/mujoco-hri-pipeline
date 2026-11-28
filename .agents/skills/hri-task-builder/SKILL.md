---
name: hri-task-builder
description: Build or extend this repository's MuJoCo G1/Sharpa HRI scenes, scripted actions, recording adapters and verified examples. Use for scene references, physical grasp coordination, trajectory repair and bounded data collection.
---

# HRI task builder

Read repository `AGENTS.md`, `docs/capabilities.md` and `docs/controllers.md` first.
This standalone MuJoCo workflow was adapted from the owner's robosuite task builder;
robosuite paths, wrappers and publishing scripts do not apply. The private benchmark
manual is not bundled. Preserve supplied task IDs and label new thresholds as local
engineering decisions. Work in this clone using `scripts/run.sh` and bootstrap.

## Scene and task

Follow [scene references](references/scene-reference-workflow.md) when authoring a
scene: use the user's picture; otherwise ask once and, if unavailable, research real
settings online. Record dimensions, assumptions and sources. Keep asset licenses and
hashes. Use contrasting task objects, physical support geometry, clothed human meshes,
and head/left-wrist/right-wrist cameras with synchronized calibration.

Define object initial and goal poses, support/ownership, human contribution, allowed
contacts, protected objects and ordering before planning. See `docs/workflow.md` and
`docs/task_contract.md`. Keep current-state policy observations separate from private
future human schedules. A scene preview or an animation ending cannot prove success.

## Actions and coordination

Read [grasp and handover](references/grasp-and-handover.md) for new grasps. Consult
matched human-action evidence before choosing palm orientation and approach. Fit
object-relative contact frames, shoulder/elbow/torso posture and finger shape. Keep
wrist adjustment and fallback available. Test full loaded paths, including inactive
fingers, both arms, utensils, placement and withdrawal; endpoint IK is insufficient.

Before connecting IK endpoints, read `docs/motion_design.md`. Choose compatible
waiting/grasp/receiving postures, then specify palm AND torso-relative elbow routes.
Do not substitute detour audits for motion design. Preserve bounded wrist fallback,
but record its cost. A short hand path with more wrist bend or longer duration is
not automatically more natural. Compare measured data from the same initial state.
A local `allowed_stop_phase` admission cannot authorize a full or longer execution.

Lower or withdraw idle arms to a nearby clear posture. Check reset/rejoining paths,
including both arms during torso turns. Do not teleport the base/cart to simulate
mobile repositioning: the released robot is anchored. Naturalness claims require
recorded anatomical and rate checks, not just smooth interpolation.

Drive actors on the same clock with observed-state gates. A human may reach early
and hold, but takeover requires object alignment and sustained physical support.
Shared-space entry requires sustained measured clearance. No sticky fingertips,
task-object welds, state overwrites during execution, friction inflation or weakened
success predicates. Attached incidental human props are allowed only when unrelated
to task success, explicitly disclosed and collision-enabled.

## Efficient repair and collection

Use [bounded improvement](references/small-improvement-loop.md) and
`docs/checkpoint_repairs.md`. Diagnose the earliest failure, save full compatible
state, and test the affected suffix rather than repeating unchanged waiting. Check
joins and downstream retreat. Changed models, shared grasp assumptions or current/
past phases invalidate a cache. Checkpoint tests establish continuation equivalence,
not a complete repaired manipulation. Do not promote the unfinished posture fix.

After a local pass, require one full from-reset physical trial, independent task,
contact and human-motion checks, and fresh issued-command replay. Retain failures and
provenance. Optimize unnecessary pauses only after validity; preserve clearance waits
and evidence dwell. Record pre-action state/control pairs, external human inputs,
terminal state, contacts, source/model hashes and camera availability. Keep visual
acceptance separate (`human_review: pending`) until the user reviews it.

Use the supported controller entrypoints. The pinned plate runtime is a verified
baseline; experiment in a new study without changing it. Scale object resets before
new task families; preserve failed attempts and held-out seeds. A component pass does
not establish the entire H1-03 task. Keep review cards clearly labeled by scope and
show only admitted successes in the successful gallery.

Publishing and third-party messaging require the owner's explicit request; this
skill supplies no standing authorization. Continue authorized engineering work while
visual feedback is pending.

For palm-only orientation changes, try axial wrist roll with shoulder/elbow/torso
held at their targets before enabling more joints. Keep axial roll separate from
wrist pitch/yaw bending. Validate the actual task frame, joint range and swept hand;
record a reason before recruiting the upper arm. Joint-limit compliance is not
human-like motion. See the joint-role correction in `docs/motion_design.md`.

For reaching, establish a shoulder/elbow transport reference from the action and
human evidence before solving hand alignment. Keep a comfortable elbow bend and
direction; overlap wrist alignment and finger preshaping instead of imposing a
wrist-first reach or sequential pauses. `try_wrist_roll` is for isolated orientation
changes. `h103_design_reach.py` is the small experimental plate adapter; it does not
retarget human motion or repair later transfer joins. Run admission and physical
continuation with the study's frozen runtime first on `PYTHONPATH`, then replay and
review. See the short workflow in `docs/motion_design.md`.

For new tasks, use the shared `scripts/arm_motion.py plan REQUEST --output OUT`
and `sample PLAN --time SECONDS` interface for free reach, empty-hand retreat and
isolated palm flip. Map the robot's joint roles, reference posture, task frame,
finger preshape and collision partners explicitly; do not copy H1-03 joint angles
or rewrite its interpolation in each adapter. Read `docs/arm_planning.md` for the
request schema and controller handoff. Proposals never grant physical admission;
moving humans, self-collision, coupled hand limits, loaded transport and phase joins
still require task-specific validation. Do not silently migrate pinned controllers.

Current motion-review priority: correct shoulder/elbow posture, side swings and
excessive extension. Wrist bend and roll are allowed to support a natural grasp;
do not reject a candidate merely because it uses more wrist motion. Maintain real
joint limits, clearance and smooth coordination, and report wrist use separately.


For isolated palm alignment, a failed axial-roll-only test does not reject all
three wrist DOFs. Permit wrist roll, pitch and yaw within real limits before
recruiting large shoulder/elbow changes. Use explicit joint-role weights and a
comfortable measured reference; report the actual full palm-frame error.

The experimental floating-base G1 adapter is described in docs/floating_reach.md.
It removes anchoring and robot gravity compensation, uses bounded motor torques,
and requires measured foot support, slip, COM margin, contacts and command replay.
Do not infer grasp admission from balance/position checks: the current free reach
has a 17.6-degree orientation error. It does not validate walking or loaded motion.

Repair from current measured pose AND velocity. Preserve the existing goal and
unaffected trajectory; revise the local segment and screen its joins against the
current scene. Reuse a compatible full integration checkpoint for physical suffix
execution. A qpos-only proposal is not a checkpoint, and an anchored checkpoint is
incompatible with a floating model. Keep local proposal, geometry admission and
physical continuation distinct; do not restart all planning for a small correction.
