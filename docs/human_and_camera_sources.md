# Human bodies, actions, contact measurements and robot cameras

> Research/development notes retained for technical context. Historical selections and study paths below are not the public release inventory. Use [current capabilities](capabilities.md), [controllers](controllers.md) and [data](data.md) for supported examples and commands.

Sources checked 2026-11-25. Only entries explicitly marked active are used in the model.

| Source | Status and use | Limits |
|---|---|---|
| [MakeHuman](https://github.com/makehumancommunity/makehuman) | **Active mesh, skeleton and weights**, pinned at `a8bc2d54ff0ac92e78ff71431b1023eda42bf482`; hashes/license in `assets/vendor/makehuman/manifest.json` and `LICENSE.ASSETS.md` | The selected assets are CC0; application code has separate licensing. One base body, not a scanned identity collection. |
| [Human-Robot Gym](https://github.com/TUMcps/human-robot-gym) | Inspected as a robosuite HRI reference; mesh not active | Separate rights for SMPL-derived body assets were not established. |
| [Human-Robot Animations](https://github.com/JakobThumm/human-robot-animations) | Candidate Vicon motion clips, including handover families; not integrated | Needs skeleton retargeting and contact-aware adaptation. Repository MIT license does not replace checking each imported asset. |
| [HumEnv](https://github.com/facebookresearch/humenv) | Candidate MuJoCo human motion environment; not active | CC BY-NC 4.0 and separate SMPL model terms; not an unrestricted body asset source. |
| [SMPLSim](https://github.com/ZhengyiLuo/SMPLSim) | Candidate SMPL/MuJoCo simulation and control tooling; not active | Requires separately licensed SMPL assets and retargeting. |
| [Assistive Gym](https://github.com/Healthcare-Robotics/assistive-gym) | Physical HRI/contact modeling reference; not active | PyBullet, requiring a MuJoCo adaptation. |

The six active synthetic profiles span 1.55–1.85 m height and 0.90–1.12 horizontal scale,
with four clothing material palettes. They are named in `human_profiles.py`. They vary
source vertices, skeleton and collision hulls consistently. These geometric variations
are not an anthropometrically validated population or independent identities.

The four local action families are reach/hold, delayed reach/hold, reach/withdraw and
withdraw/re-enter. They are deterministic smooth joint trajectories, suitable for controlled
counterexamples and reproducibility. They are not motion-capture clips. All 24 body/action
combinations have finite-pose checks; only selected combinations have full robot trials.
The fork receiver now has object-conditioned finger closure and measured contact
feedback. This does not upgrade the older body/action clips to validated human motions. An early human reach is allowed if it holds and waits; takeover is gated
by object pose and measured physical support rather than clip time.

## Collision and contact evidence

The constrained fork receiver retains 58 mocap bones, including arm twist segments
and individual finger segments. Older actors retain 54. The new seven-coordinate
arm and independent motion checks are described in [human motion](human_motion.md). Skin vertices
are assigned by dominant retained-bone weight, and each bone's convex hull becomes a
colliding MuJoCo mesh. [MuJoCo mesh documentation](https://mujoco.readthedocs.io/en/stable/XMLreference.html#asset-mesh)
explains convex-hull collision behavior. The visible deforming skin and collision hulls
are separate: this is not exact triangle-level deforming skin, soft tissue or calibrated
biomechanics. Hull gaps/concavities and kinematic actuation remain fidelity limitations.

`HumanContactMeter` runs every 1 ms and records contact point, body region, other category,
normal/tangential/resultant force, torque, normal impulse, duration, penetration and closing
speed. Force on the human is transformed into world coordinates with the correct contact
side sign. These are solver loads, not human mass estimates, tactile hardware readings,
pressure maps or injury probabilities. Kinematic actors can exert unrealistic forces. Fixed furniture against a mocap
actor may generate no response constraints, so the fork motion audit also queries
mesh distances explicitly. Absence of a force record does not prove clearance.

Controlled probe evidence is archived in `human_contact_20261125_193333`: a 60 g sphere
hits a mesh-derived torso region at 0.5 and 1.0 m/s, producing peak normal forces about
3.147 and 6.374 N, and impulses 0.03380 and 0.06779 N·s. Both contacts last 0.037 s.
This validates detection, direction and integration—not a physical injury threshold.

## Three mounted cameras

[Unitree XR Teleoperate's official device guide](https://github.com/unitreerobotics/xr_teleoperate/blob/main/Device.md)
documents head camera choices and two optional wrist cameras for data collection,
including left/right D405 units. [TeleImager](https://github.com/unitreerobotics/teleimager)
is the related capture/streaming reference. Neither is a newly imported runtime dependency.

This workcell therefore uses `robot_head`, `left_wrist` and `right_wrist`, attached to the
torso/head mount and respective W01 palm roots. These are provisional virtual extrinsics;
the Unitree bracket geometry is not validated on W01, and the fixed head does not imply
a movable neck. Rendered sensor shells have no collision/mass and do not model wiring.

Fork episodes export synchronized 640×480 RGB, optical depth and segmentation at 5 Hz.
Calibration includes K, current optical-to-world transform, parent body, local mounting
transform and timestamp. Robot/human state and contacts have their own higher rates.
`check_robot_views.py` checks timestamp equality, rotations, positive finite depth,
object segmentation visibility and moving wrist extrinsics. Visibility in one pose is
not proof of reliable perception throughout an eventual pickup trajectory.


H1-03 adds male and female source morphs, real CC0 clothing/hair/eye meshes and
two distinct actors. See [the dining actor source and control notes](h103_diners.md)
for asset manifests, UV fitting, dining references and the two explicit utensil modes: attached incidental props by default, or dynamic right-hand tracking for physical free-fork retention. The oracle discloses the selected model; neither mode is a biomechanical human model.
