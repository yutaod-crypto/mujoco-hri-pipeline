# Fork handle-first handover contract

The default task is **DEV-FORK-R2H-001: pick up the fork near its neck, offer its handle,
let the human take it, then retreat**. It is a user-requested example related to H2-02's
handle-first delivery mechanism, not the full tool-use/return/reset workflow.
See [fork_handle.json](../tasks/fork_handle.json) and task_pipeline.md (development reference; not distributed).

The fork is a free 40 g rigid body, approximately 205 mm long, with a 14 mm wide,
3 mm thick handle. These are local engineering dimensions. In fork coordinates, +X
points toward the handle and −X toward the tines. Robot contact belongs near the neck
(X −5 to +15 mm); human grip belongs on the handle (+55 to +130 mm). The task oracle
provides the current world positions and orientation of these regions.

The ownership sequence is:

1. Fork supported on two ordinary utensil rests; valid reset without penetration.
2. Robot approaches and pinches the neck with opposing fingers, lifts and retains it
   without support from the rests/table. The handle remains available.
3. Human reaches and holds a separated receiving pose; robot delivers the retained fork
   with the handle toward the receiving hand and tines away.
4. Human thumb and another finger grip only the handle. Measured support and low relative
   motion persist while the robot still holds the neck.
5. Robot opens; the human retains the free fork under gravity; robot retreats.

Human contact on the tines, fork head/neck, nonreceiving hand or other body regions fails.
Robot contact blocking the handle invalidates the proposed neck grasp. No adhesive
actuator, equality attachment, friction inflation or object-pose override is permitted.
The 30 degree handle presentation cone, 2 mm region tolerance and support/dwell thresholds
are local simulation heuristics, not safety standards or force-closure certification.

The selected full example and measured evidence are in
fork_handover.md (development reference; not distributed). The default executable definition is
[fork_handover_anatomical.json](../tasks/fork_handover_anatomical.json).
Its explicit object-goal planner runs validation → coordinated geometric search →
complete physics forecasts → independent audits and replay → bound plan → fresh
execution → audits/data export → curated review. See
[object-goal planning](object_goal_planning.md). Older tripod recordings with invalid
human anatomy are archival evidence and are excluded from the current gallery.

Robot stance is anchored and the receiving human is kinematic. The one validated
example does not establish performance across body/action variants, hardware calibration,
or the manual's additional tool return/reset stages. Visual acceptance remains pending.

The [old package definition](../tasks/held_receive.json) is retained as a diagnostic.
Package/box grasp tests cannot establish fork success. The v0 contract (development reference; not distributed)
and assisted prototypes remain archival only. The review page admits complete verified
physical handovers; user visual review is recorded separately as pending.
