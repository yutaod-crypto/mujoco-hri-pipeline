# Design arm motion before generating joint trajectories

Choose object-relative grasp/contact frames and compatible whole-arm postures before
joining endpoints. Design a continuous palm route and a torso-relative elbow route,
then solve all seven arm joints together. This makes elbow posture part of trajectory
generation instead of leaving redundant shoulder motion to a wrist-only IK target.

The experimental `ReachIntent` / `design_reach` API in
`src/hri_benchmark/natural_reach.py` combines palm and elbow route errors, palm
orientation, wrist reserve, elbow bend, upper-arm elevation and joint continuity.
The G1 adapter rejects incompatible elbow branches before optimization. Corridor and
posture acceptance is separate from collision/physics admission and visual review.
It is an engineering prior, not a learned human-motion model.

1. Define object initial/goal pose, support, contact region and palm approach.
2. Select waiting, grasp, receiving and nearby rest postures together. Prefer
   shoulder/elbow and available torso coordination; keep bounded wrist fallback.
   Reject incompatible endpoint choices instead of forcing a stretched transition.
3. Specify obstacle-aware palm and elbow routes and gradual orientation change.
   Solve coordinated arm joints. A straight palm path alone is insufficient.
4. Include unused arms, lowering/withdrawal and the next rejoin. A nearby lowered
   pose is enough if reaching the body's side would introduce a collision.
5. Bound interpolation derivatives, then check both arms, fingers, humans, utensils,
   fixtures and held objects on the same clock. Keep observed clearance/support gates.
6. Use a compatible checkpoint for the changed segment. After a local pass, full-task
   promotion still requires complete execution, independent audits and fresh replay.
   Compare measured motion and retain regressions, including time and wrist use.

## Reproduce the bounded proposal

Install/bootstrap the repository first, then download the paired study:

```bash
python scripts/fetch_motion_comparison.py
./scripts/run.sh scripts/prepare_motion_comparison.py experiments/approach_inputs
./scripts/run.sh scripts/h103_design_motion.py \
  experiments/approach_inputs experiments/approach_design --phase left_ready:left
```

Use fresh output directories. This produces `candidate_turn_plan.json`,
`motion_intents.json` and `design_report.json`; it does not run physics. The report
binds the proposal to the actual scene/plan/intent hashes. Retiming or editing a plan
requires refreshed evidence, followed by full geometry screening. The downloaded
executed plan is the derivative-bounded retimed version used in the recording.

Without `--phase`, the development adapter also proposes left withdrawal and right
receiver preparation. Those endpoint pairs were rejected in the current study.
**The adapter preserves grasp endpoints; it does not yet choose new grasp/transfer
postures or optimize torso movement.** The design rules above describe the required
workflow; this restricted implementation is not a complete whole-body planner.

Current engineering defaults: minimum geometric elbow bend 20°, maximum upper-arm
elevation 100°, preferred wrist pitch/yaw 45°, palm corridor 65 mm, elbow corridor
35 mm. The G1 adapter permits an explicit 80° bounded wrist fallback. These are local
configuration choices, not universal human biomechanical or injury limits.
The geometric elbow angle differs from the motor encoder value.

`motion_design.required` requires passing hash-bound evidence in both trial and
checkpoint entrypoints. Metadata-only design annotations do not invalidate an
otherwise identical checkpoint; reset, model, human configuration, executed prefix
and other controller assumptions remain protected. A certificate with
`allowed_stop_phase` can authorize only that local continuation. It cannot admit a
full trial or a longer suffix. The pinned `controllers/plate_verified` is unchanged.

## Current evidence and remaining repair

[The paired data and video](../examples/motion_design_comparison_v1/) show a 70.7%
shorter pregrasp hand path and successful physical pickup, but 38.7° more wrist bend,
3.7 s additional duration and higher joint-acceleration RMS. It is **not promoted as
an overall naturalness improvement**. Only one nominal state was evaluated.

The full proposal's receiver endpoint pair traverses a nearly straight G1 elbow
configuration, while the withdrawal starts too high and misses its elbow corridor.
Changing start/grasp/transfer postures is required before another full comparison.
Do not hide these problems by cropping the full task, increasing playback speed,
relaxing criteria or treating a successful pickup as a successful transfer.
Locomotion remains a later task; the current model is anchored.

Recompute measured metrics from the downloaded paired states (no physics rollout):

```bash
./scripts/run.sh scripts/render_motion_comparison.py evaluations/paired_metrics
```

Add `--render` with `MUJOCO_GL=egl` to regenerate the comparison video and mounted
camera export. Rendering requires `ffmpeg` on PATH, or `FFMPEG_BINARY` pointing to its
executable. Original source data stays unchanged; derived scene hashes identify the
relocated asset paths. The released video and camera data already have export checks.

### Assign joint roles before solving orientation changes

For an isolated palm flip, first test an axial wrist-roll trajectory with the
shoulder, elbow, torso and other wrist joints held at their current targets.
Check the actual grasp frame, palm position, roll travel limits and the full swept
hand/finger geometry. Axial roll is a normal orientation control, not the same as
large wrist pitch/yaw bending; do not suppress it merely because it is named wrist.
If roll alone cannot reach the required frame, check bounded wrist pitch/yaw while
keeping the upper arm fixed. Release shoulder/elbow/torso only for a documented
position, clearance or orientation requirement. Redesign incompatible waiting and
grasp poses instead of preserving them and accepting a compensating contortion.
For reaching, coordinate positioning joints with this orientation choice; do not
create an unnecessary stop between two physically compatible portions.

Track axial-roll travel and reversals separately from bending. Motor limits,
collision clearance and a successful grasp do not establish human-like posture.
Do not label a robot pose anatomically valid without a matched reference or a
calibrated convention. The current generic free-arm optimizer does not implement
this hierarchy; its physically passing comparison remains an unaccepted motion
prototype. The wrist-only 180-degree probe was kinematic, at a straight wrist,
from -90 to +90 roll; it was not a collision or physical grasp trial.
