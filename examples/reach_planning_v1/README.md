# Shoulder/elbow transport with overlapping hand alignment

This is a **successful local pickup and experimental motion comparison**. It does
not establish a complete transfer, improved overall naturalness or cross-task
manipulation success. [Watch the video](../../docs/media/reach_planning.mp4).

Both clips start from the same physical state at 17.94 s. Left is the previous
82.74 s development recording; right is the new shoulder/elbow transport proposal.
Playback is 1× simulation speed; the shorter clip holds its endpoint with a label.
The new run stops at `left_carry` entry, before the unrepaired transfer joins.

| Measured pregrasp approach | Previous | New |
|---|---:|---:|
| Duration | 6.26 s | 5.40 s |
| Palm travel | 60.3 cm | 42.3 cm |
| Peak upper-arm elevation | 95.7° | 61.6° |
| Peak shoulder-yaw angle | 148.9° | 103.7° |
| Minimum geometric elbow bend | 58.5° | 52.9° |
| Peak wrist pitch/yaw bend | 41.2° | 52.0° |
| Joint-acceleration RMS | 0.152 rad/s² | 0.277 rad/s² |

Through the entire approach up to closure, axial wrist-roll travel falls from
75.0° to 26.6°. Bending is different from axial roll. Wrist bending increases, which
is not a failure by itself: the current review prioritizes shoulder/elbow posture
and avoiding swings and excessive extension. Joint acceleration also increases,
so a smoother-motion claim is not established. Visual acceptance is pending.

The local 10.54 s execution lifted the plate 12.9 cm with zero forbidden contacts
and 13.37 N peak summed plate contact force on one hand. A fresh replay reproduced
all 527 commands and 10,540 physics steps with zero recorded state error. This
replay starts from the archived full checkpoint, not from reset.

The small study used two physical attempts: an earlier wrist-led pickup and this
shoulder/elbow-led pickup, both local passes. A naive delayed-wrist route with
linear elbow extension was rejected for table intersections before physics. The
revised reference retains elbow flexion longer while the shoulder raises the arm.
Its timing is an engineering choice, not retargeted human motion.

## Reuse the planner

Read [the shared request/plan/sample interface](../../docs/arm_planning.md).
It supports free reach, empty-hand retreat and isolated palm rotation on an
explicitly mapped seven-joint arm. It is not tied to plate names or H1-03 phases.

```bash
python scripts/fetch_motion_comparison.py
./scripts/run.sh scripts/prepare_motion_comparison.py experiments/reach_inputs
./scripts/run.sh scripts/h103_design_reach.py experiments/reach_inputs experiments/plate_proposal
./scripts/run.sh scripts/arm_motion.py plan experiments/plate_proposal/arm_request.json --output experiments/plate_free_reach
```

The adapter reproduces the physically tested plan exactly. The generic CLI
reproduces its pregrasp joint path to less than 1e-14 radians and passes its static
fixture check. This does not replace the study's moving-human, whole-robot, finger
firmware and physical admission. Later transfer/withdrawal joins remain unrepaired;
do not execute the complete suffix merely because the pickup passed.

This Git example includes video, measured reports and planner reproduction commands.
The new raw state/control and camera archives remain in the development workspace;
they are not included in the older `motion-design-v1` download. The local camera
export has 106 synchronized frames per head/left-wrist/right-wrist camera at 10 Hz,
with RGB, depth, segmentation, intrinsics and optical-frame transforms. Decorative
food transforms are recorded separately and do not alter object physics.

[Comparison metrics](comparison.json) · [Physical report](report.json) ·
[Fresh replay](replay_report.json) · [Package validation](../../docs/arm_planning_validation.json).
The original eight verified examples and their pinned controllers are unchanged.
