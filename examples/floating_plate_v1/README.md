# Complete floating-base one-plate cycle

Continuous from-reset recording: **66.06 s**, including **17.96 s** observed
wait. Left pickup, right support, loaded in-place turn, bimanual cart placement,
release and lowered arms. Human visual acceptance remains pending.

[Full video](../../docs/media/floating_plate.mp4) ·
[Mounted cameras](../../docs/media/floating_plate_cameras.mp4) ·
[Controller and reproduction](../../docs/floating_plate.md)

- Exact issued-command replay: maximum position error 0,
  velocity error 0.
- Maximum plate tilt: 9.95°; peak individual hand contact:
  4.78 N. These retain the original engineering gates.
- Minimum left/right foot loads: 93.6/126.7 N;
  maximum slip 0.335 mm.
- Final stable released cart support: 6.860 s.
- Human collision and recorded motion results: [physical audit](independent_audit.json),
  [human audit](dining_motion_report.json). Human mesh contact forces are approximate
  kinematic solver evidence, not injury measurements.

[All attempt records](attempts.json) and [retained reports](retained_reports/) include
failures. Right-only transport was not successful; this is an added two-hand
placement strategy. No full multi-batch H1-03, walking, population naturalness or
cross-reset robustness claim. The earlier anchored examples remain available.

[Shared-tool validation](shared_tools_validation.json) and
[measured-frame equivalence](shared_frame_equivalence.json) document the reusable
code extraction. Shared mathematical tests do not certify other physical tasks.

```bash
python scripts/fetch_floating_plate.py --cameras
./scripts/run.sh scripts/replay_floating_plate.py demonstrations/floating_plate_v1 episode --relocate-assets
```

Core data: 1 kHz states, velocities, issued motor commands, human transforms and
contact/support evidence; full integration checkpoints and exact source snapshot.
Optional cameras: head and both wrists, 20 Hz videos, 5 Hz RGB/depth/segmentation,
calibration and frame-to-state indices. Downloads verify archive and file hashes.
