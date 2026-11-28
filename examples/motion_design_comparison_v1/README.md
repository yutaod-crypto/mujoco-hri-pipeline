# Paired approach and pickup study

This is a **verified local physical pickup and experimental motion comparison**,
not a new complete plate-transfer example or a promoted controller. Both recordings
start from exactly the same simulator state at 17.94 s. Only the left pregrasp reach
changes; the old grasp endpoints and subsequent pickup commands are retained.

[Watch the side-by-side video](../../docs/media/motion_comparison.mp4).
Left is the previous 82.74 s development recording; right is the new hand/elbow-route
proposal. The video runs at 1× simulation speed. The previous clip holds its endpoint
after pickup, with an explicit label; neither action is sped up to match the other.

| Measured left pregrasp reach | Previous | New |
|---|---:|---:|
| Palm path length | 60.3 cm | 17.6 cm |
| Largest deviation from endpoint line | 23.5 cm | 1.5 cm |
| Duration | 6.26 s | 9.96 s |
| Peak wrist pitch/yaw | 41.2° | 80.0° |
| Minimum geometric elbow bend | 58.5° | 58.5° |
| Maximum upper-arm elevation | 95.7° | 95.8° |
| Joint-acceleration RMS | 0.152 rad/s² | 0.203 rad/s² |

The shorter hand route does **not** establish better overall naturalness: wrist bend,
duration and joint acceleration increased. Shoulder elevation is almost unchanged.
The next motion repair must jointly choose the waiting, grasp and receiving postures;
retiming this route alone cannot remove those tradeoffs. The user objects to the twisting approach; naturalness is not accepted. See
[the recorded feedback](review_feedback.json).

The new 17.44 s local execution lifted the plate 12.5 cm, with zero forbidden contacts
and 13.84 N peak summed plate-contact force on one hand. All 872 issued controls
replayed with zero state error from the archived checkpoint. The portable replay also
reconstructs the shared prefix from reset; it does not inject recorded state.
See `portable_replay.json` for that separate check.

One nominal initial state, one geometric proposal, one local physical attempt and one
checkpoint replay were used. There is no success-rate or full H1-03 claim. Receiver
preparation, carrying, withdrawal and idle-arm posture still need redesign. The old
50.90 s public plate controller is unchanged.

Download and replay with:

```bash
python scripts/fetch_motion_comparison.py
./scripts/run.sh scripts/replay_motion_comparison.py
# Optional head + both wrist RGB/depth/segmentation/calibration:
python scripts/fetch_motion_comparison.py --cameras
```

Large archives live in the experimental `motion-design-v1` release. The download
manifest verifies archive size, SHA-256 and every extracted file. Core data includes
recorded controls/states, source, scene, contacts, plans, checkpoint provenance,
comparison metrics and the original baseline prefix. `files_sha256.json` binds the
original replay inputs; the download manifest additionally covers package extras.
The camera archive contains 175 frames per camera at 10 Hz, state indices and
simulation timestamps. Segmentation channels are MuJoCo object ID and object type,
with -1 background. Background depth may equal the far plane; mask it using
the background segmentation value. `T_world_from_camera_optical` maps optical +X right, +Y down,
+Z forward into world coordinates; depth is metres along the optical axis.
Decorative food positions are exported separately from unchanged physics geometry.

For a new geometry-only proposal, run the commands in
[the motion-design guide](../../docs/motion_design.md). Passing a local geometry
certificate cannot authorize a full physical trial. Loaded motion and collision
validation remain separate requirements.
