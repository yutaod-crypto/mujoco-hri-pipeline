# Working on this HRI pipeline

Read README.md, docs/capabilities.md, docs/controllers.md and
.agents/skills/hri-task-builder/SKILL.md before proposing a task change.

Use `./scripts/run.sh` from this repository. Run `python scripts/bootstrap.py`
after installation. Keep dependencies, assets, task definitions and evaluators
versioned. Use the supported entrypoints in docs/controllers.md; the repository
also contains historical development helpers that are not supported task adapters.

Ask once for a scene reference picture when none was supplied; if none is available,
research realistic settings and dimensions online and record sources/assumptions.
Define object initial/goal states and the human's contribution before trajectories.
Keep policy observations separate from private future human schedules.

Prefer measured transitions over independent robot/human timers. No sticky robot
fingertips, task-object attachments, object-pose writes during execution, altered
friction to hide failure, or relaxed success predicates. Incidental attached human
props must be declared, collision-enabled, and unrelated to task success.

Plan the whole body and complete approach/retreat. Establish shoulder/elbow transport
from the action and human evidence before solving wrist alignment. Overlap these
motions without sequential pauses; do not generalize an isolated palm flip into a
wrist-first reach. Use shoulder/elbow/torso for
positioning, and try axial wrist roll first for an isolated palm flip while holding
the upper arm still. Treat wrist pitch/yaw bending as a separate bounded adjustment.
Check the required frame and swept hand before enabling additional joints. Lower or
withdraw idle arms when a screened path exists. Screen rejoining and reset paths
against both humans, held utensils, objects, fixtures and self. The anchored model
cannot walk: never implement repositioning by teleporting the root or cart.

Prioritize comfortable shoulder/elbow transport, avoiding side swings and excessive
extension. Wrist bending and axial rotation remain useful orientation controls;
increased wrist use alone is not a naturalness failure. Keep actual joint limits,
clearance and motion continuity, without forcing upper-arm contortions to save wrist
motion. Report wrist measurements separately from this posture priority.

For new arm-task adapters, use the shared request/plan/sample API in
docs/arm_planning.md. Supply task-specific frames and references; keep shared
joint-role planning in the library. Its static proposal checks do not replace
moving-human, coupled-hand, loaded-object or complete phase-join admission.
Use docs/manipulation_pipeline.md for task-independent measured grasp frames,
timing checks and state-based repair. Configure arbitrary object/effector/joint
names; do not generalize plate angles, presets or thresholds. Check full collision
subtrees so inactive fingers and tools are included. Reconstruct grasp frames after
contact geometry changes, preserving the task's object goal and ownership contract.

Use one component and a small explicit attempt budget. Preserve every failure.
Resume near the faulty segment with a compatible full checkpoint where supported;
do not reconstruct a physical checkpoint from qpos alone. A local continuation is
not an end-to-end success. Require full from-reset execution, independent physical
and human audits, and fresh issued-command replay before promotion. Optimize
unnecessary pauses only after validity; preserve evidence dwell and observed waits.

The released verified plate controller is in controllers/plate_verified. Keep it
unchanged when testing posture proposals. Do not relabel the experimental posture
fix, geometry checks, or full H1-03 task as verified. Separate successful examples,
scene previews and failed diagnostics in any review UI.

Run relevant tests and `python scripts/bootstrap.py`; test relocated use for path
changes. Never commit downloaded episode archives, caches, credentials, private
reference images, or unlicensed assets. Publishing is allowed only when explicitly
requested by the repository owner; this file grants no standing permission to
publish future work or message third parties.


For isolated palm alignment, a failed axial-roll-only test does not reject all
three wrist DOFs. Permit wrist roll, pitch and yaw within real limits before
recruiting large shoulder/elbow changes. Use explicit joint-role weights and a
comfortable measured reference; report the actual full palm-frame error.

The experimental floating-base G1 adapter is described in docs/floating_reach.md.
It removes anchoring and robot gravity compensation, uses bounded motor torques,
and requires measured foot support, slip, COM margin, contacts and command replay.
The historical free reach retains a 17.6-degree orientation error. The separate
docs/floating_plate.md package admits one complete bimanual plate cycle after
physical/human audits and replay; this does not validate walking or new resets.

Repair from current measured pose AND velocity. Preserve the existing goal and
unaffected trajectory; revise the local segment and screen its joins against the
current scene. Reuse a compatible full integration checkpoint for physical suffix
execution. A qpos-only proposal is not a checkpoint, and an anchored checkpoint is
incompatible with a floating model. Keep local proposal, geometry admission and
physical continuation distinct; do not restart all planning for a small correction.

Screen unused fingers as part of the full hand, with positive clearance margin for
tracking error. Fold them during a clear approach when necessary; do not move the
preferred upper-arm branch merely to rescue an unused finger. Preserve measured
initial velocity through reference differentiation as well as the position blend.
Keep loaded grasp targets during rejoining, but start empty fingers from their
measured state. Clear fixtures before relaxing orientation and lowering idle arms.
A two-hand placement must be labeled separately from a required one-hand takeover;
never silently replace the task's ownership contract to declare success.

Validate actual timed samples before and after correction using the shared
motion_reference API or check_motion_reference.py. Long phase labels can hide
fast jumps followed by holds. Treat these as proposal checks; cross-task physical
success requires each adapter's execution, contact gates and independent audits.

Verify idle-pose semantics from measured point heights and descent, with a fixed
scene frame and adapter-specific bounds (`pose_contract.lowered_points`). Never
infer lowering from a phase name or encoder preset. Keep whole-path clearance,
posture and physical support checks active.
