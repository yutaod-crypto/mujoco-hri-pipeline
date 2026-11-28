# Coordinated object-goal planning

> Research/development notes retained for technical context. Historical selections and study paths below are not the public release inventory. Use [current capabilities](capabilities.md), [controllers](controllers.md) and [data](data.md) for supported examples and commands.

The fork template now has an executable `planning` block in
`tasks/fork_handover_anatomical.json`. It declares the initial object pose, allowed
calibrated grasp-library indices, receiving-pose search offsets, physics-attempt
budget, and goal conditions. These are local engineering choices.

The terminal goal is relational: human handle support, no robot contact, and robot
retreat. An exact terminal fork orientation is deliberately not required because
the freely simulated fork settles during load transfer. Before human closure,
presentation must meet the declared position/orientation tolerances for 0.25 s,
in addition to the existing handle-direction and retained-neck-grip gates.

## Executed pipeline

1. Validate the declaration. Reject unknown fields, nonfinite poses, tilted reset
   orientations unsupported by the horizontal-rest adapter, out-of-budget searches,
   and goals that change the neck/handle ownership contract.
2. Transform the calibrated palm pose and vertical approach with the initial fork
   pose. Preserve object-relative finger placement. Move and rotate the two ordinary
   utensil rests consistently. This is scene initialization only; during execution
   the fork remains a free body. Finger closure still uses a calibrated primitive.
3. Enumerate grasp indices and receiving-pose offsets. Sample 25 robot approach and
   25 transport waypoints, then 45 human reach/alignment poses. Solve robot position
   and orientation and bounded anatomical human IK; check robot/human/fixture
   collisions and explicit human/fixed-fixture overlap. Reject infeasible proposals.
4. Rank feasible proposals by robot joint-path travel plus a penalty for moving the
   calibrated receiving pose. The current default compares three receiving poses
   and one calibrated neck grasp. This finite search is not a global optimizer.
5. Try complete physics forecasts in rank order, up to the declared budget. Each
   proposal must pass exact fresh action replay, independent contact/ownership and
   object-goal checks, palm-down pickup checks, and the complete human-motion audit.
   A failed proposal remains archived; try the next feasible proposal.
6. Bind the selected inputs, model, controller sources, search report and physical
   evidence into a plan. A fresh execution uses exactly that selected configuration.
   Changed inputs, controller snapshots, search evidence or selection invalidate it.
7. Audit the execution, export synchronized human and robot views, and admit it to
   review only after verification. Pickup and full-sequence selection use the same
   recording when the pickup excerpt is available.

`plans/search_*.json` records every screened configuration, geometric rejection,
score, physical attempt and selection. Geometry checks are sampled proposal filters;
the actual grasp, load sharing, finger opening and retreat are validated by physics.
The independent full-motion audit also checks nonadjacent human self-intersection.

## State-aware transport

After unsupported pickup, measure the actual fork-to-palm transform. Interpolate
fork position and orientation toward the selected receiving pose, then transform
that object path into palm targets. Do not assume the fork remains exactly in its
nominal reset orientation after settling in the pinch.

During transport, `GraspTracker` observes the current relative transform. Translation
below 4 mm and rotation below 0.30 rad stay within the deadband. Beyond the deadband,
update the target transform at at most 0.01 m/s and 0.10 rad/s. Drift beyond 15 mm or
0.52 rad stops the attempt. Record drift, applied correction and correction counts in
`measurements.json`. These bounds accommodate the calibrated fork's ordinary settling;
they are not general slip-stability or safety guarantees. Large drift has a bounded
failure response, not an implemented regrasp recovery.

The existing robot joint velocity/acceleration filtering, derivative-retimed human
alignment and screened/retimed retreat remain active. Object transport currently
uses the existing nominal six-second position path and 4.5-second rotation path;
this change does not claim time-optimal motion or motion-capture naturalness.

After a complete example passes, use the [timing-refinement pass](trajectory_timing.md)
to remove idle padding and revalidate the whole interaction before updating review.

## Commands and variation tests

```bash
./scripts/run.sh scripts/fork_example.py validate
./scripts/run.sh scripts/fork_example.py plan --no-render
MUJOCO_GL=egl ./scripts/run.sh scripts/fork_example.py run --plan plans/FORECAST.json
./scripts/run.sh scripts/fork_example.py review demonstrations/EXECUTION
./scripts/run.sh scripts/check_object_planning_variations.py --cases reset_x_plus reset_yaw_plus
```

The variation harness writes explicit definitions, logs and results under
`evaluations/object_planning_*/`. Available cases include ±3 mm X translation,
+3 mm Y translation, ±2° yaw and a 5 mm human stance shift. Each requested case
runs a fresh complete forecast and action replay. Available cases are not evidence
of success until their results exist. This small development suite is not held-out
benchmark coverage of human bodies/actions or a statistical success estimate.

The planner uses exact simulator state and a known receiving model. Current-state
observations remain separate from private future actor inputs. Initial poses,
geometry, mass/inertia, selected grasps, goal criteria and predicted object/palm/wrist
waypoints are available in the task, execution configuration and bound oracle plan.
The G1 remains anchored; the MakeHuman receiver remains scripted and kinematic.
