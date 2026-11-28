# Author a scene, action and recorded example

Start from a supported manipulation family in [controllers.md](controllers.md).
Keep the task definition and evaluator separate from the proposed controller. This
pipeline helps a coding agent implement and test a task; it does not generate a
working arbitrary task from a sentence without engineering.

1. **Reference the environment.** Ask for a photo once if none was supplied. Continue
   independent task work while waiting; if no photo is available, research comparable
   real settings and dimensional references. Record URLs, estimated dimensions and
   task adaptations in a manifest such as `configs/scenes/h1_03_reference.json`.
   Keep private photo pixels out of distributable assets.
2. **Define state and evidence.** Specify object initial poses, target pose/support/
   owner, permitted contacts, protected dishes, human contribution and required
   ordering. Choose contrasting task-object colors. Full H1-03 requires more than
   the included single cup/plate components. Define success before controller tuning.
3. **Construct geometry.** Separate visual meshes, collision hulls, fixture support
   planes and free task objects. Preserve source licenses/hashes. Add head and both
   wrist cameras with calibration. Put decorative food in the dish's local frame;
   massless noncolliding decorations must not change grasp physics.
4. **Plan in object coordinates.** Use the known initial/goal state to select grasp
   surfaces, approach direction, palm orientation, placement and withdrawal. Consult
   matched human-action references for a new manipulation. Fit shoulder/elbow/torso
   posture and fingers jointly; allow bounded wrist adjustment and fallback. Check
   the entire loaded path and idle arm, not just wrist endpoints.
5. **Coordinate observed events.** Human and robot use one simulation clock. An early
   human reach may remain holding until the object arrives. Measure support before
   donor release. In shared dining space, require continuous observed path clearance
   before entry and preserve the waiting interval in exported videos. Future actor
   schedules are private evaluator information, not policy observations.
6. **Execute and diagnose.** Use a small declared attempt budget, record failures,
   and diagnose the first failing phase. Screen changed joins, loaded motion and
   retreat, then use compatible [checkpoints](checkpoint_repairs.md) to test the
   affected suffix. Preserve model parameters and success thresholds during repair.
7. **Admit and collect.** A local pass is not an episode success. Require a full
   from-reset trial, contact/task/human-motion checks and fresh command replay.
   Record visual acceptance separately. Archive states, commands, external actor
   inputs, terminal state, contacts, event evidence, models and source hashes.

Only optimize timing after a valid trajectory exists. Measure actual joint rates
and pauses over the whole approach, closure, lift, transfer, release and withdrawal.
Remove fixed waits that serve no evidence or clearance purpose. Keep required
contact dwell and human-clearance waits. Smooth commands alone do not imply smooth
measured motion.

Lower or withdraw unused arms along a screened path; a nearby low pose is enough.
Use shoulder/elbow/torso coordination for major positioning while keeping the wrist
available for alignment. Include both arms, utensils, people and fixtures when the
torso rotates. Base relocation around the cart is a future mobile-control option;
the released anchored model cannot perform it.

Scale one task first: sample feasible object resets, replan, retain failed resets
and report all attempts. Keep development and held-out seeds separate. Then add a
new task adapter with its own contract, controller, observation schema and evaluator.
Eight selected examples do not establish a generalization success rate.
