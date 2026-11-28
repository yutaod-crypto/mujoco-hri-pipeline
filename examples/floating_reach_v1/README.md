# Floating-base free reach, not a pickup

[Watch the 13-second recording](../../docs/media/floating_reach.mp4).
The robot reaches toward the plate's pregrasp frame and returns with an empty hand.
The pelvis is unactuated; the original joint motors balance the robot through foot
contact. No gravity compensation or external support is enabled.

Balance, position tracking, contact checks and exact issued-torque replay passed.
**Pregrasp orientation is still 17.64° off**, so grasp-frame admission is pending.
Diners are fixed at an observed snapshot; dynamic HRI coordination was not tested.
The crouched reset starts 3 cm farther back than the anchored example.

**Pose feedback (2026-11-28):** the user prefers this grasp pose. Preserve its
shoulder/elbow configuration during local alignment corrections.
[Recorded feedback and scope](review_feedback.json).

- `report.json`: frozen physical reach result; does not claim manipulation success.
- `replay_report.json`: 1,300 commands / 13,000 physics steps, zero state error.
- `measured_motion.json`: actual arm and pelvis movement.
- `data_validation.json`: orientation gap, effort/joint limits and packaging checks.
- `geometry_report.json`: planned pose, swept geometry and support margin.
- `attempts.json`, `standing_report.json`, `failed_reach_report.json`: all three trials.
- `request.json`: the task frame and wrist diagnostic that motivated this study.
- `local_readjust_report.json`: proposal from measured state at 3 s, endpoint retained;
  it has not been physically executed or admitted.

[Commands, controller design and limitations](../../docs/floating_reach.md).
These files publish video, reports and reproducible commands. Raw state/control,
integration checkpoints and archived runtime source remain in the development
study; they are not part of the earlier motion-comparison download.
