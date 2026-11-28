---
name: hri-task-builder
description: Build or extend this repository's MuJoCo G1/Sharpa HRI scenes, scripted actions, recording adapters and verified examples. Use for scene references, physical grasp coordination, trajectory repair and bounded data collection.
---

# HRI task builder

Read repository `AGENTS.md`, `docs/capabilities.md` and `docs/controllers.md` first.
This workflow was adapted from the owner's robosuite task builder; robosuite paths
and wrappers do not apply. The private benchmark manual is not bundled. Preserve
supplied task IDs and distinguish local engineering thresholds from benchmark rules.
Work in the clone with `scripts/run.sh` and bootstrap.

## Scene and task

Use [scene references](references/scene-reference-workflow.md): use a supplied image;
otherwise ask once and, if unavailable, research realistic settings/dimensions.
Record assumptions, asset provenance/licenses and hashes. Use contrasting task
objects, physical supports, clothed human meshes and calibrated head/wrist cameras.

Define initial/goal object poses, support/ownership, human contribution, allowed
contacts, protected objects and ordering before motion. See `docs/task_contract.md`.
A preview or animation ending cannot prove success. Keep future human schedules out
of policy observations; drive all actors on one simulation clock.

## Reusable action design

Read `docs/manipulation_pipeline.md` for shared tools versus adapter responsibilities.
Use `docs/arm_planning.md` for the joint-role request/plan/sample API. Supply task
frames, joint mappings, posture evidence and contacts; do not copy plate joint
angles, timings, finger shapes or numerical limits into unrelated tasks.

For new grasps read [grasp and handover](references/grasp-and-handover.md) and consult
matched human-action evidence. Design comfortable shoulder/elbow transport and palm
routes before IK; checking detours afterwards does not replace motion design.
Avoid excessive extension and side swings. Overlap wrist alignment and finger
preshaping with transport. Wrist bend/roll are allowed; do not force upper-arm
contortions merely to minimize wrist use. An isolated palm flip can try axial roll
first, then the other wrist DOFs within real limits before recruiting the upper arm.
See `docs/motion_design.md`; joint-limit compliance alone is not human naturalness.

Use shared `object_frames.py` to capture actual object-to-effector transforms after
stable contact, and remeasure after grip changes. Compose goals from those frames;
solve IK in scratch data and execute through actuators. Shared `motion_reference.py`
checks actual timed samples and repairs position/velocity joins. The
`check_motion_reference.py` CLI takes arbitrary model joint names and explicit rates.
A long phase label can conceal a fast jump followed by a hold: screen before and
after rejoining rather than shortening the correction to hide an overshoot.

Screen entire hands including inactive fingers, tools and both arms. Arm requests
can select `moving_subtrees`/`obstacle_subtrees`; direct-body lists omit descendants.
Use positive clearance allowance for tracking error, including release and retreat.
A released hand may need curled fingers until it clears a fixture. Clear the
fixture before relaxing orientation and lowering; select a nearby clear rest pose
instead of forcing every idle arm to the body's side. Check resets/rejoins too.
Verify actual endpoint height/descent with `pose_contract.lowered_points`, using
adapter-defined point names, a fixed scene frame and bounds. For arm CLI requests,
supply the `lowered_pose` contract when lowering is required. A joint preset or a
phase called "lower" does not prove the hands descend. Keep path collision and
posture checks; endpoint semantics alone are insufficient.
Use `contact_contract.object_contact_violations` to keep tracking task objects
through release and withdrawal, with adapter-defined permitted supports/partners.
Robot-only collision checks can miss a released object hitting a fixture. Clear
each hand from the object before larger lowering or orientation changes.

Keep observed clearance and sustained grasp/load/release gates in the task adapter.
A human may reach and hold, but takeover requires aligned objects and measured
support. Bimanual placement and one-hand takeover are different ownership contracts.
No sticky robot fingertips, task-object attachments, friction inflation or live
object/root pose writes. Incidental human props may be attached only when unrelated
to success, declared, and collision-enabled. Anchored models cannot walk; floating
balance or an in-place turn does not validate locomotion.

## Repair and collection

Use [bounded improvement](references/small-improvement-loop.md) and
`docs/checkpoint_repairs.md`. Diagnose the earliest failed segment, retain failures,
and use a small explicit attempt budget. Restore compatible integration state once
for a local diagnostic; qpos alone is not a physical checkpoint. Preserve current
velocity through both blending and differentiation. Loaded fingers retain their
calibrated command targets; empty fingers rejoin from actual state. Changes to
model, human timing or prior grasp assumptions invalidate incompatible cached state.

A local pass does not establish full success. Require continuous from-reset
execution, independent physical/human audits and fresh issued-command replay before
promotion. Record pre-action states/commands, actor inputs, terminal state, contacts,
source/model hashes and camera availability. Keep visual acceptance pending until
reviewed. Optimize redundant pauses after validity; retain observed waits and evidence
windows. No new task is validated merely because shared unit tests pass.

Use documented entrypoints; preserve pinned verified controllers while experimenting.
Scale object resets before new task families and retain held-out failures. A plate
component does not establish complete multi-batch H1-03. Label successful examples,
previews and diagnostics clearly. Publishing and messaging require the owner's
explicit request; this skill grants no standing authorization. Continue already
authorized work while visual feedback is pending.
