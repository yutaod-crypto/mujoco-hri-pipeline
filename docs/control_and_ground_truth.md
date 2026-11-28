# Control and planning observations

> Research/development notes retained for technical context. Historical selections and study paths below are not the public release inventory. Use [current capabilities](capabilities.md), [controllers](controllers.md) and [data](data.md) for supported examples and commands.

The current timing and motion contract is in synchronization.md (development reference; not distributed).
It supersedes the old fixed-time robot phase schedule. The default reset starts the
open right hand in an elevated ready pose; this is initialization, not a lift skill.

## W01 hand operation

`W01Controller` addresses joints and actuators by their official names, never by an
assumed G1 array offset. Each hand has 22 independent joint targets. Commands use radians.
Presets are `open`, `relaxed`, `pregrasp`, `pinch`, `tripod`, `power`, and experimental
object-fitted `precision_box` / `opposed_sphere` configurations. A named pose is an
initial guess, not a promise that an object is held.

Commands are intersected with model ranges, the manufacturer's firmware soft limits,
and [Sharpa's coupled FE/AA lookup tables](https://github.com/sharpa-robotics/sharpa-urdf-usd-xml/tree/main/wave_01/W01_firmware_joint_limits).
The implementation reads the vendor constants without requiring their Isaac Lab / Torch
runtime. LUT limits are checked at measured and commanded flexion. A velocity/acceleration
filter interpolates commands; LUT clipping and contact stops can override smoothness.
The current hand effort caps (2 Nm proximal, 0.6 Nm distal) are **local simulation
choices**, not verified W01 hardware ratings. Contact feedback limits additional flexion
with a small preload; it is not a calibrated tactile impedance controller.

The G1 agent interface accepts a palm-root pose and hand target per arm. A 6D Jacobian
IK solver computes joint targets, followed by rate-limited position actuation. Live
robot or object qpos is never assigned by the controller; only reset initializes qpos.
G1 remains anchored with gravity compensation. Wrist mounting and inertias are still
provisional. IK residuals are reported. This is not collision-free motion planning,
whole-body balance control, or proof of human-like motion quality.

A realistic next controller should compose: grasp family and object-frame approach →
pre-shaping → collision-checked approach → synchronized closure → contact confirmation
→ a short physical lift/retention test → transport → supported release → retreat.
Missing contact, slip or excess force must cause retry/regrasp rather than activating
a weld. The test harness already uses an actuated wrist, free object, physical contacts
and a lift/hold measurement, with no attachment constraint.

Useful primary implementations for the next stage:

- [Sharpa RL Lab](https://github.com/sharpa-robotics/sharpa-rl-lab): manufacturer training
  examples and grasp generation; Isaac Lab rather than a native MuJoCo controller.
- [Sharpa MuJoCo/Unilab example](https://github.com/Mingrui-Yu/sharpa_rl_unilab): in-hand
  rotation and grasp caches. A cached stable initial grasp does not demonstrate pickup.
- [Sharpa Manus SDK](https://github.com/sharpa-robotics/sharpa-manus-sdk): human hand
  retargeting and control examples. Useful for capturing natural pre-shaping; physical
  contact validation remains necessary after retargeting.

## Agent API

```python
from hri_benchmark.workcell import build_workcell
from hri_benchmark.workcell_env import WorkcellEnv
xml, human, config = build_workcell('assets/generated/my_scene.xml')
env = WorkcellEnv(xml, human)
metadata = env.schema
obs = env.observe()
palm = obs['bodies']['right_hand_C_MC']['position']
obs = env.step({'right': {
    'position': [palm[0], palm[1], palm[2] + 0.03],
    'hand': 'pregrasp', 'contact_guard': True,
}})
```

Position denotes the palm root in world metres. Optional `quaternion_wxyz` is normalized
and expressed in world coordinates. `hand` accepts a preset or 22 radians in `SUFFIXES`
order. An omitted arm holds its command. Physics advances at 1 kHz; agent steps are 50 Hz.
`workcell_demo.policy()` is a tiny current-state yield example. It demonstrates control
and data access, and does not claim to execute package restocking.

## Available ground truth

`metadata.json` describes the static model; `oracle_observations.jsonl.gz` contains one
complete current-state oracle per agent step. There are no future action timestamps,
private actor schedules, success flags or hidden condition IDs in the agent oracle.

| Data | Meaning |
|---|---|
| Named body poses, world velocities | Robot, fork (or archived packages) and human bones; quaternion order wxyz |
| qpos / qvel and joint map | Entire simulator configuration, DoF ranges and array addresses |
| Actuator controls and forces | Position commands, scalar actuator forces and generalized effort/bias |
| Geometry | Shapes, local/world transforms, size, mesh IDs, collision bits, friction, body mass/inertia |
| Human state | Current 58-bone transforms for the anatomical fork receiver; 54 in legacy actors; kinematic velocities from consecutive observations |
| Contacts | Geom pairs, position, signed distance, contact frame and wrench; force also transformed to world |
| Task description | Object names, target positions and intended workflow phases |
| Camera frames | RGB PNG, depth NPY in metres, native ID/type segmentation NPY, downsampled colored point cloud |
| Camera calibration | K, world-from-optical-camera transform, image dimensions and timestamp |

Camera optical axes are x right, y down, z forward. Depth is optical-axis depth, not
Euclidean ray length. Segmentation distinguishes `mjOBJ_SKIN` from `mjOBJ_GEOM` IDs.
The model file retains the full mesh/skin geometry for exact reconstruction. A skin
is visual-only: the collision representation is explicitly separate. Exact ID passes
use no multisampling, which otherwise mixes integer labels at object boundaries.
RGB, depth and segmentation are rendered from the same frozen state.

New fork recordings export three mounted cameras at 5 Hz and 640×480: head and both
wrists. Each image set shares the same simulation timestamp. Camera extrinsics are
recorded at each frame because the wrist mounts move. Historical records may have only
two sparse cameras; inspect each episode's metadata and camera_frames.json. The 50 Hz oracle is dense at the agent rate. Its contact records are
instantaneous samples. New recordings additionally log applied controls and robot–human
and robot–fixture contacts at every 1 kHz physics step in `physics_audit.jsonl.gz`.
This is not calibrated hardware force sensing or a continuous clearance proof. `trajectory.h5` states precede the corresponding `actions.json`
commands. `ctrl_before_command` records the existing controller state, **not** the
next applied low-level control. Fresh replay executes agent commands through the
recorded controller implementation. Human motion inputs and source hashes are retained.

All ground truth is privileged oracle information: it enables planning/debugging and
an upper-bound baseline. A later vision track should obtain object/human estimates
from camera data rather than silently mixing oracle information into perception tests.

## Fork-specific observations

The task oracle names only `fork` in the active scene. `fork_spec` defines neck, handle
and tine coordinate ranges; `grasp_region_positions_world` and `handle_direction_world`
provide current geometry for planning. The visual blue handle band adds no collision
or mass. `fork.py:contact_regions` rejects wrong-region support and reversed presentation;
`ContactTransferEvidence` also checks actual forces/velocities. These predicates cannot
substitute for a demonstrated pickup or human grasp. Future actor schedules remain private.

Human contact telemetry now includes all object/human, fixture/human and robot/human
contacts at 1 kHz, with body-region force, impulse, duration, penetration and relative
approach speed. See [human_and_camera_sources.md](human_and_camera_sources.md).

## Palm-down fork controller parameters

The palm-down development candidate is in `configs/fork_palmdown_candidates.json`.
W01 local +X is the calibrated palmar normal; the commanded pickup orientation maps
it to world down. The approach remains a separate 10 cm vertical trajectory.
`grasp_axis_local` is the fork-frame outward direction toward the thumb. Opposing
normal efforts and world-up weight compensation become finite actuator position
offsets through J-transpose times force divided by actuator gain. No object force,
attachment, pose update or friction increase is introduced. Unused fingers are
curled and candidate joint targets are clipped against firmware limits.

The receiver configuration separates the final fork pose from the waiting hand.
`fork_quaternion` specifies the intended carried-object frame; `fit` stores wrist
and finger geometry relative to that frame. `ready_wrist_offset_local` moves the
open waiting hand in the fork frame while preserving the final object goal.
After measured presentation, the human aligns to the observed fork, then closes.
`other_finger_flexion` keeps unused fingers clear of the robot. These are scripted
MakeHuman poses, not imported motion-capture trajectories.

The optional `surface_centered` receiving controller regulates squeeze while
centering the inner fingertip surface on the handle. Tangential speed is capped at
6 mm/s, per-command finger changes at 0.02 rad, and the existing local joint envelope
remains in force. The legacy pinch defaults to 2.5/2.8924 N; the selected tripod uses separate targets below. Contact force is measured
from MuJoCo, not inferred from finger closure. The human remains kinematic.

Posture verification is separate from physical success.
`scripts/audit_palm_orientation.py --check-design full` measures all saved states,
requires robot approach/closure/lift/hold at most 15 degrees from world down and
human retention/retreat at most 45 degrees. These are local design limits, not
biomechanical comfort limits or visual acceptance. Its evidence binds scene, states
and measurements by hash. A complete example still needs independent support,
release, retention, retreat, contact, no-assistance and fresh-replay checks.


## Historical three-finger receiver and oracle forecast

`configs/fork_receiver_tripod.json` declares thumb/index/middle, normal-force targets
3.5/3.9/0.6 N, and fork-local contact anchors/normals. These are feedback targets,
not hard force bounds. The selected run measured a 12.602 N transient and 1.626 mm
maximum penetration. Middle MCP/PIP/DIP flexion and MCP abduction occupy parameters
12–15; legacy pinches retain 12 parameters. Joint increments remain bounded at
0.02 rad per 20 ms command; contact-anchor tangent motion at 4 mm/s. Current measured
forces continue to be logged when the finger commands are held fixed.

The waiting offset is 8 cm laterally in the fork frame. The 0.8 s Cartesian human
approach avoids sweeping over the handle tip. Closure is followed by a 2 mm
articulated lift and bounded robot-index effort yielding. The same 70%-weight,
0.30 s load-sharing gate precedes robot opening. Independent final retention checks
require all three declared fingers, correct contact regions and zero robot contact.

`oracle_fork_plan.py` binds exact fork geometry, mass/inertia, initial state, grasp
configurations, control sources and the verified forecast. Source snapshots must
match the code used by the forecast. Executed events are compared with predicted
events; ownership changes remain measurement-gated. See oracle_planning.md (development reference; not distributed).
The selected task requires robot pickup palm-down. Human overhand posture remains
a separate failed diagnostic for this oblique receiver, explicitly reported in the
palm evidence rather than presented as a passed overhand design.


## Current anatomically constrained receiver

The default definition is `tasks/fork_handover_anatomical.json`, using
`configs/fork_receiver_anatomical.json`. The source MakeHuman mesh and weights are
unchanged; 58 retained bones include arm twist segments. Both arms use a calibrated
three-axis shoulder, elbow hinge, forearm rotation, and two-axis wrist. The earlier
three-finger episode above is archived because its unconstrained arm is invalid.

The receiver is scripted and kinematic. It waits at a separated pose, follows a
bounded curved approach over the handle tip, closes thumb/index around the handle,
and holds its grip while the robot yields at most 5 mm and opens. The normal-force
targets are 5 N per receiving finger, not hard force ceilings. Source physics,
friction coefficients and object freedom are unchanged. The W01 opening includes
a geometry-checked 0.20 rad thumb reserve to accommodate fork settling before
retreat. All transfers require a new full physics forecast and fresh execution.

`human_motion_checks.json` independently decodes recorded arm transforms, checks
joint axes/ranges/rates, bone continuity, nonadjacent arm/torso hulls and fixed
furniture overlap. Kinematic-versus-fixed overlap can produce no force response,
so explicit geometry checks complement the 1 kHz force audit. The gallery requires
both these checks and the physical handover audit. Front/side human views and the
pickup excerpt share the full recording's states and simulation clock.
See [human motion](human_motion.md) for limits, timing and research provenance.

## Bimanual arm-joint and waist commands

`WorkcellEnv.step()` additionally accepts `waist_yaw_rad` and, for either arm,
`joint_positions_rad` instead of Cartesian position/orientation. The seven arm
values are shoulder pitch, shoulder roll, shoulder yaw, elbow, wrist roll,
wrist pitch and wrist yaw, all in radians. Hand commands remain the 22 W01
joint targets or a named hand preset. A command cannot mix Cartesian and joint
arm targets. Nonfinite, malformed and out-of-range requests are rejected.

These are actuator targets, not state playback. Arm commands use the configured
velocity/acceleration filters. The waist command is limited to 0.6 rad/s and
1.2 rad/s². The physical state, actuator outputs and measured speed/contact
checks remain authoritative. `actions.json` records exactly the issued requests;
`trajectory.h5` records each pre-command state and the terminal state. The archived
runtime and reset inputs allow fresh control replay without pose correction.

The plate controller uses bounded measured tilt correction and a maximum 4 mm
cart contact search. Neither writes the plate pose. Private geometric forecasts
may inspect future actor timing for admission; the agent-facing oracle contains
current human poses and contact data, not the future human schedule.
