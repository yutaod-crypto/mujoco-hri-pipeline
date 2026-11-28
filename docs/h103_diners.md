# Two dining actors for H1-03

> Research/development notes retained for technical context. Historical selections and study paths below are not the public release inventory. Use [current capabilities](capabilities.md), [controllers](controllers.md) and [data](data.md) for supported examples and commands.

The dining context uses two facing, clothed MakeHuman adults, with the G1 at the
service side. Each has a 40 g fork in the right hand. The default context mode attaches the incidental fork to the wrist with the fingers posed around its handle, as authorized by the user. These forks are outside the manipulation-success criteria; their collisions remain active. An optional `free_contact` mode tests physical holding. The male grip includes a
separately fitted middle-finger support, while the female uses opposed thumb/index
contacts with other fingers curled nearby. The locally scripted
motions approach the plate, raise the utensil toward the mouth and lower it, with
a two-second offset between guests. These are dining gestures: food acquisition,
chewing, swallowing and utensil pickup are not simulated.

## Assets and rendering

The base mesh, skeleton and weights come from the pinned MakeHuman source already
used by this project. Male and female source morph targets produce different body
shapes. MHCLO barycentric mappings fit actual garment meshes to those shapes;
transferred skin weights animate the clothes. Imported UVs are converted to
MuJoCo's texture convention. Shirt/trouser meshes, shoes, eyes and hair are from
the [MakeHuman CC0 system assets](https://static.makehumancommunity.org/assets/assetpacks/makehuman_system_assets.html).
The male uses `male_casualsuit01` and `short01`; the female uses
`female_casualsuit01` and `bob01`. Both use `shoes04` and low-poly brown eyes.
Clothing is skeletal skinning, not a cloth dynamics model.

Pinned revision, source URLs, licenses and per-file SHA-256 hashes are in
`assets/vendor/makehuman_appearance/body_manifest.json` and
`assets/vendor/makehuman_appearance/system_assets/manifest.json`.
The original downloaded files remain unchanged. Alternate outfits are downloaded
but are not claimed as tested body/action diversity.

The supplied dining-room photo remains the layout reference. Following
[RoboCasa's scene methodology](https://robocasa.ai/assets/robocasa_rss24.pdf), the
pipeline separates furniture layout, material/style choices, physical geometry
and rendering fidelity. Smooth pedestal meshes, photographed wood and fabric,
correctly seated actors and a better camera/light arrangement replace several
rough details. Materials are CC0 [Poly Haven wood](https://polyhaven.com/a/wood_table_001)
and [fabric](https://polyhaven.com/a/fabric_pattern_07), with a separate provenance
manifest. Red woven cushions are a deliberate departure from the reference's pale
seats. Rendering is native MuJoCo; this does not reproduce RoboCasa's optional
Omniverse photorealistic rendering or import a RoboCasa kitchen.

## Role-based attachment policy

Use `attached_context` only for an incidental human prop whose manipulation does
not contribute to task success. The fork is a fixed child of its wrist, with the
fitted grasp pose retained. Export its role, parent, local transform and attachment
mode; reconstruct its current world velocity from observed transforms. Keep its
collision geometry active and include prop contacts and swept clearance in audits.
Kinematic props can exert unphysical loads and do not respond dynamically to hits.
Their holding cannot be scored as a physical grasp or transfer.

The seven returned/active dishes are task objects and retain free joints. Objects
handled by the robot, physically returned by a guest, handed over, or otherwise
used in completion predicates cannot use this shortcut. The builder rejects
attachment requests for those roles. `tasks/h1_03_table_clearing.json` records the
policy. The original contact-only utensil run is preserved under
`evaluations/h103_free_utensil_validation` with a separate exact fresh replay.

The clearing cart is stationary, with visible wheels and physical support surfaces.
It is empty in this context recording: no robot collection or plate placement has
run. The oracle identifies its target zones and current dish-support contacts;
a contact alone does not certify a completed collection or stable placement.

## Optional physical utensil mode

A moving mocap surface does not provide the same velocity-dependent contact
behavior as a dynamic hand. Initial tests with purely kinematic fingers retained
a static fork poorly and lost it during transport. A geometry-only finger fit was
therefore insufficient. Those development attempts remain separate from review.

In `free_contact` mode, each right wrist and finger bone is a dynamic free body servo-tracked to a
mocap target using compliant tracking constraints. These constraints drive only
the human hand bones. Neither fork participates in an equality constraint, has an
actuator, receives an applied object wrench or gets post-reset pose writes. The
rest of each actor remains kinematic. This is a mixed scripted actor, not a
musculoskeletal model; servo tracking does not establish biomechanical fidelity.

Fingers oppose the handle with normal contact. Fork friction remains
`0.8 0.005 0.0001`; human collision friction remains `0.5 0.005 0.0001`.
Contact compliance is explicitly recorded (`solref=0.007 1`,
`solimp=0.95 0.99 0.001`), with 4D frictional contacts. Elliptic friction cones use `impratio=100`
to improve tangential constraint accuracy. The 10-ratio development run retained
the forks but showed excessive rotational creep, so it was rejected after an
additional utensil-axis audit. This change follows MuJoCo's [friction drift guidance](https://mujoco.readthedocs.io/en/stable/modeling.html#preventing-slip).
Material friction coefficients remain unchanged, and the NoSlip postprocessor
stays disabled. The benchmark records these solver settings; they are not hardware
calibration. The final checks separately bound axis drift (10 degrees) and tip
error (35 mm), in addition to contact retention and grip-center drift. The initial held-fork reset
includes less than 0.7 mm modeled thumb/index pad preload and a smaller
middle-finger preload where used. It does not demonstrate acquiring a
utensil from the table. Body and clothing collision envelopes are per-bone convex
hulls, not exact deforming triangle surfaces or tissue pressure sensors.

The plate and mouth are utensil-tip goals. Chairs are moved 15 cm back from
the initial two-person layout to give the forearms space at the table edge. The offline planner fits bounded arm
coordinates and screens the hand, upper-arm and forearm/sleeve collision envelopes against the
table. `scripts/h103_screen_dining.py` independently checks 701 full poses against
the actual furniture meshes before the full-physics recording. Endpoint fitting is followed by a complete physics cycle and sampled swept
clearance checks. Failure never becomes task success by changing a label.

Eating phases are informed by [EatSense](https://homepages.inf.ed.ac.uk/rbf/EATSENSE/)
and [whole-body eating kinematics](https://pmc.ncbi.nlm.nih.gov/articles/PMC8553040/).
These sources motivate distinct plate, transport and mouth phases and staggered
behavior; no motion-capture data was imported. Joint limits and timing thresholds
remain local engineering bounds. User visual acceptance is still required.

## Evidence and reproduction

```bash
MUJOCO_GL=egl ./scripts/run.sh scripts/h103_screen_dining.py
MUJOCO_GL=egl ./scripts/run.sh scripts/h103_dining_motion.py
MUJOCO_GL=egl ./scripts/run.sh scripts/h103_dining_motion.py --replay
MUJOCO_GL=egl ./scripts/run.sh scripts/h103_scene_preview.py
```

Use `--utensil-mode free_contact --out evaluations/NEW_FREE_RUN` on the recording
command for a new physical holding diagnostic. Replay reads the mode stored in
the recording. The default attached recording explicitly sets
`grasp_retention_evaluated=false`; attachment consistency is not grip evidence.

The recording command writes synchronized 50 Hz states and terminal state, 1 kHz
contact logs, command-coordinate and measured wrist/grip metrics, a 14-second
motion preview and its diagnostic report. The robot holds its posture throughout.
The replay command resimulates controls in a fresh instance. The preview command exports static scene views, three mounted RGB-D/segmentation camera
samples, calibration, current-state oracle, asset manifests and source hashes.
The oracle identifies each guest, current activity, arm commands, observed body
transforms and velocities, utensil identity and contact wrenches. Future waypoints,
phase offsets and transition times are excluded from policy observations.

This validates only the dining context to the extent reported in
`dining_motion_report.json`. It does not complete H1-03 clearing, demonstrate
physical food transfer, validate a population of bodies/actions or provide a
training-ready full-task dataset. The main review keeps this clearly labeled
context page separate from completed fork handovers.

## Shared plate-access variant and active left arms

The separate `h103_shared_workspace_v1` scene puts the blue returned plate beneath
the female diner's left-hand reach and the purple later plate beneath the male
diner's reach. Both left hands move between their place setting and a nearby
napkin while the right hands retain their incidental forks. The robot's unused
left arm starts in a lower posture. These are authored motions with the existing
anatomical bounds, not motion capture. The original cup scene is preserved.

`HumanWorkspace` exports present collision-mesh bounds for the entire human and
incidental utensils. Each plate has an explicit candidate approach volume. AABB
intersection, inflated by 25 mm, conservatively marks it occupied; a distant wrist
cannot hide a forearm crossing the volume. This is a candidate workspace filter,
not a validated swept volume of a particular W01 grasp. The 25 mm margin and
300 ms continuous-clearance requirement are local engineering settings. Stale,
missing or reversed observations reset the timer. Re-entry revokes the signal
immediately. No private actor schedule enters the gate.

The blue plate is designated returned in this scene. The purple plate remains
with its guest even when the surrounding space clears. Return permission, access
clearance, actual robot reachability, physical retention and release remain
separate requirements. There is no plate-manipulation claim in the context clip.

Reproduce the bounded context run and independent checks:

```bash
MUJOCO_GL=egl ./scripts/run.sh scripts/h103_shared_scene.py record evaluations/NEW_SHARED_RUN
./scripts/run.sh scripts/h103_shared_scene.py replay evaluations/NEW_SHARED_RUN
./scripts/run.sh scripts/h103_audit_shared.py evaluations/NEW_SHARED_RUN
```

The run stores 50 Hz states/current-state oracle, 1 kHz contacts, access observations,
source snapshots and its scene configuration. `h103_audit_shared.py` decodes actual
recorded bone rotations, reconstructs arm coordinates, checks bone continuity and
recomputes the gate from recorded geometry. Fresh replay resimulates the fixed
robot controls and human inputs. Neither state playback nor the access signal
establishes a successful robot clearing episode.

`PlatePickupAdmission.filter_start(observation, object_name, proposed_action)` is
the task-controller start interface. It returns an empty command while access is
blocked, while clearance is being confirmed, or when the dish is active/not
returned. The caller must already be outside the approach volume. The proposed
action is admitted only after all three observed conditions pass. This start
filter does not implement in-motion braking or a recovery trajectory.
