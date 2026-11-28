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
