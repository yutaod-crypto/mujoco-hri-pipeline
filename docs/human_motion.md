# Human movement and anatomical checks

> Research/development notes retained for technical context. Historical selections and study paths below are not the public release inventory. Use [current capabilities](capabilities.md), [controllers](controllers.md) and [data](data.md) for supported examples and commands.

The former fork example used a general three-axis elbow and assigned the residual
hand orientation to an unrestricted wrist. Its waiting wrist command was approximately
[-172.75, -19.60, 43.56] degrees in world-aligned Euler coordinates. Physical fork
retention did not establish a feasible human pose. That recording remains archived
and is excluded from the current handover gallery by the human-motion requirement.

## Arm model

The corrected MakeHuman actor retains 58 source bones, including upper/lower arm
twist segments and 30 finger bones. Source meshes, skeletal locations and skin
weights are unchanged. Forearm rotation is applied to the retained distal forearm
segment, allowing the source skin weights to distribute twist along the forearm.
It is no longer implemented as an arbitrary wrist spin.

Each arm has seven kinematic coordinates: shoulder flexion, shoulder abduction,
shoulder axial rotation, elbow flexion, forearm rotation, wrist flexion and wrist
deviation. The elbow uses a hinge calibrated from the source upper/forearm plane;
the wrist has two axes. The neutral shoulder frame aligns the upper arm with gravity
and the elbow bending plane with the actor's forward direction. The source bind
elbow angle is explicitly removed when interpreting flexion. Both arms, including
the idle arm, use the same constrained construction.

| Coordinate | Current local design range, degrees |
|---|---:|
| Shoulder flexion | -25 to 100 |
| Shoulder abduction | 5 to 65 |
| Shoulder axial rotation | -75 to 75 |
| Elbow flexion | 15 to 130 |
| Forearm rotation | -80 to 80 |
| Wrist flexion | -35 to 35 |
| Wrist deviation | -25 to 25 |

These are engineering bounds for this scripted example, not universal human range
of motion or clinical thresholds. Position and orientation are solved together.
An unreachable hand pose fails explicitly; the controller cannot repair it with
an extra wrist rotation. Changing the grasp or handover location requires a new
full physics forecast and execution.

The initial reach interpolates bounded joint coordinates with a quintic time law,
which produces a curved hand path. Alignment to the observed fork uses continuous
bounded IK waypoints, a clearance arc over the handle tip, and shape-preserving
cubic interpolation. Timing is computed from peak joint speed/acceleration and
wrist speed after applying the quintic clock; total joint travel alone does not
bound speed on a curved path. The receiver waits until presentation;
grasp, load transfer and release remain conditioned on physical contact evidence.
The human holds a steady grip during transfer. The robot yields down by at most
5 mm through its arm actuators, then opens and retreats after measured support.
No object forces or poses are imposed.
These trajectories are scripted. They are not imported motion-capture clips.

## Recorded-state validation

`scripts/audit_human_motion.py` reconstructs joint coordinates from the saved bone
rotations rather than trusting controller success flags. It checks all recorded
50 Hz poses and the terminal pose for:

- Joint limits and off-axis elbow/forearm/wrist rotations.
- Fixed upper-arm/forearm lengths and forward-kinematic continuity.
- Joint speed, joint acceleration and wrist speed.
- Complete, uniformly sampled physics-audit coverage; empty logs cannot pass.
- Nonadjacent forearm/hand versus torso/head collision meshes.
- Human–fixture contact loads from the separate 1 kHz physics audit.
- Explicit human–fixture mesh distances, including fixed counters that do not
  generate response constraints against a mocap human.

Current motion ceilings are 1.5 rad/s, 12 rad/s² and 0.65 m/s wrist speed; the mesh
intersection tolerances are 3 mm for nonadjacent arm/torso hulls and 1 mm
for furniture hulls. These are local screening choices, not validated
comfort or injury criteria. Collision hulls approximate skin, and the human remains
kinematic. The check is a sampled trajectory audit, not a continuous-time proof.

`human_motion_checks.json` binds its source recording by hashes. The planning and
review pipeline requires both physical transfer evidence and passing human-motion
checks. `human_motion.webp` provides synchronized front and side views of the same
recorded sequence, separate from the three robot camera streams. Automated checks
do not replace the user's visual acceptance.

`human_arm_state.npz` exposes both arms' seven named coordinates, measured
velocities and world wrist positions at every recorded state. Its JSON schema
binds the source recording. Velocities use backward differences; the export
contains no future actor commands or hidden schedule. These are observed simulated
states, not measured human motion-capture data.

## Research used and its limits

- [Real-time inverse kinematics for the upper limb (2017)](https://pmc.ncbi.nlm.nih.gov/articles/PMC5240469/)
  describes the seven-coordinate shoulder/elbow/forearm/wrist decomposition in an
  upper-limb model. It motivates separating forearm rotation from wrist movement.
  This project implements its own simplified kinematic retargeting; it does not
  import the paper's OpenSim musculoskeletal model or claim its validation results.
- [Experimental comparison of handover reaching models (2021)](https://arxiv.org/abs/2108.12780)
  finds curved conic paths fit measured unconstrained handovers better than straight
  minimum-jerk paths in its dataset. This supports checking path shape as well as
  timing. A quintic interpolator alone does not establish natural human movement.
- [ContactHandover (2024)](https://arxiv.org/abs/2404.01402)
  treats human contact access and delivery pose as part of handover planning. A
  robot grasp should not force an infeasible receiver pose. Its results do not
  validate this hand mesh, contact model or fork episode.

The active body source remains MakeHuman CC0 assets, not OpenSim, SMPL or a motion
capture dataset. Recorded human comparisons and population-level validation remain
future work. The practical acceptance target here is a connected, constrained,
collision-screened scripted arm, successful physical transfer, and clearly visible
motion for human review.
