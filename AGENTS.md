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
Do not infer grasp admission from balance/position checks: the current free reach
has a 17.6-degree orientation error. It does not validate walking or loaded motion.

Repair from current measured pose AND velocity. Preserve the existing goal and
unaffected trajectory; revise the local segment and screen its joins against the
current scene. Reuse a compatible full integration checkpoint for physical suffix
execution. A qpos-only proposal is not a checkpoint, and an anchored checkpoint is
incompatible with a floating model. Keep local proposal, geometry admission and
physical continuation distinct; do not restart all planning for a small correction.
