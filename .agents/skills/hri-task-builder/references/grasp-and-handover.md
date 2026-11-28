# Choosing a grasp and completing a handover

Use this reference for H2/H3 tasks that require physical acquisition and transfer.
The user's fork example requires a mostly top-down pickup and handle-first delivery.
Do not generalize that approach direction to every object or task.

Start with primary research or measured human demonstrations for the grasp family,
receiver's functional grasp region, delivery pose and transfer cues. Record the source,
its supported claim, and how the implementation differs. A paper about parallel jaws
or human preference does not validate W01 kinematics, contact materials, a universal
angle, or a successful physical handover. If a licensed dataset is unavailable,
identify the scripted alternative rather than claiming captured motion was used.

Useful primary references:
- ContactHandover (2024), https://arxiv.org/html/2404.01402v2 : rank robot grasps by
  stability and availability of human contact regions; optimize delivery for receiver
  reach and access. Its visibility/reachability success criterion is not sufficient
  for this benchmark's physical release and retention requirement.
- Ortenzi et al. (2020), https://doi.org/10.3389/frobt.2020.542406 : grasp strategy
  affects the receiver's ability to use the object. Keep the functional handle clear.
- Costanzo et al. (2021), https://pmc.ncbi.nlm.nih.gov/articles/PMC8138472/ : release
  should use load sharing and receiver intent cues rather than pulling force alone.
- GRAB (ECCV 2020), https://grab.is.tue.mpg.de/ : measured whole-body/hand/object
  motions and contacts, subject to its research license and model dependencies.

Before choosing palm orientation, inspect a human example matched to the object,
actor role and phase (pickup, giving, receiving or use), and record the source plus
figure or video timestamp. Check the methods: an instructed eating grasp or button
press in lieu of transfer is not a measured natural receiving grasp. If only adjacent
action evidence is available, identify the design inference and keep naturalness
unvalidated. See `docs/grasp_selection.md` for the fork-specific reference audit.

Treat approach vector, palmar normal and finger opposition as independent variables.
A vertical wrist trajectory or downward-pointing fingers does not establish palm-down
posture. Calibrate the actual hand frame: W01 right palm is +X, not its longitudinal
+Z; verify that convention against positive finger flexion for the loaded model.
Record palm-facing angle relative to gravity through the action, and distinguish it
from anatomical pronation/supination. `scripts/audit_palm_orientation.py` provides the
current frozen-record diagnostic. Keep this posture evidence separate from physical
success checks. Do not promote physical success to a naturalness claim.

For this fork task, evaluate an overhand palm-down pickup candidate and a separately
justified overhand/oblique receiving grasp. This is a task-specific design choice,
not a rule for every object or handover. Retarget arm and fingers with wrist rotation,
then repeat full execution/replay; do not reuse old contact success after rotating a
wrist. Never add adhesion or weaken contact criteria to make a new posture work.

Generate several feasible approach directions, wrist rotations and finger pre-shapes.
For a mostly top-down task, compare vertical descent with modest oblique alternatives;
state the sampled angles as engineering choices, not published optimum angles.
Evaluate the swept hand and arm geometry through descent AND finger closure. A valid
terminal grasp pose is not an accessible pickup. Keep fingers clear of the object
until intended closure, keep the receiver's region accessible, and reject initial
penetration. Include table/rest collision geometry in the search, not only the object.

Rank candidates by physical retention, correct contact regions, accessible human
handle, joint margin, clearance and measured motion. Record rejected trials and why.
Render the selected action for user review, but never use appearance alone as grasp
validation. Do not add adhesion, attachments or object pose writes to rescue a trial.

The end-to-end target remains acquisition -> unsupported retention -> accessible
handle presentation -> human contact and load sharing -> robot release -> sustained
human retention -> robot retreat. Transitions must use measured evidence and explicit
failure/recovery behavior. A successful component is a checkpoint, not completion of
a requested full example. Continue the authorized implementation after diagnosing a
failure; do not repeatedly stop at a diagnostic report when useful work remains.

A kinematic mesh human needs articulated, collision-active fingers and bounded smooth
motion. Check support forces, impulse, penetration and unwanted body contact during
closure; do not use a free-floating palm collider, hand teleportation or hidden object
support. Its contact forces are solver results, not calibrated biomechanics.

Only promote full success after independent evaluation of the entire recording,
fresh-instance action replay, no-assistance checks, and matched scene/source/data hashes.
Keep visual acceptance pending for the user. Label pickup-only and timing-only clips
explicitly and keep failures available in evidence rather than mixing unlabeled media
into the review page.

The current fork experiment details and evidence are in `docs/grasp_selection.md`
(relative to the project root); consult them before repeating the same failed grasps.

Plan opening against the observed carried object: an acquisition preshape may fail
to clear an object that has rotated in the grasp. Check subsequent withdrawal too.
A collision-free IK path can still collide during execution when joint commands
cannot track it; retime using joint motion and verify actual forces and clearance.
Do not equate a finger-open command with physical release. A receiving actor may
need a small bounded load-taking motion after contact; gate giver release on the
measured support, then validate retention and retreat independently.

Check the robot and human together at the actual carried-object transform. A receiving
fit around an ideal horizontal object can be wrong after the object settles in the
grasp. Screen transport, the receiver's waiting pose, alignment, finger closure and
retreat, including unused fingers. Reject IK residuals as well as collisions. A
waiting hand may need explicit standoff along the handle axis; the final object goal
must remain fixed while the actor waits. Validate the subsequent approach with
physics and measured support. The robot palm-down pickup gate uses at most 15 degrees from down. The experimental
overhand receiver additionally uses 45 degrees during retention/retreat. An oblique
receiver is a separate, explicitly labeled design; retain its measured palm angle
and do not claim it passes the overhand criterion. These are local design criteria,
not published comfort limits.


For a thin fork, compare a pinch with thumb/index/middle support when reachable.
Plan individual contact positions and normals relative to the center of mass;
normal force alone does not ensure torque balance. Check proximal segments as well
as fingertips: a tip inside the handle region can coexist with a forbidden knuckle
contact at the handle end. Keep each declared support finger in the recorded inputs,
force targets and independent retention checks. Screen additional W01 fingers
against the neck, head and human handle; reject a candidate that crosses these zones.

Use exact object geometry/mass/inertia and the measured post-pickup transform in the
state-oracle forecast. Test the entire proposed sequence under gravity before fresh
execution; bind accepted plans to task, source, model and evidence hashes. Replan
when these inputs change. Forecast timestamps are predictions, not release triggers.
Check wrist interpolation across Euler wrap boundaries in world rotation so a small
load-taking motion cannot turn into a full wrist revolution.
