# Fork grasp and handover design

> Research/development notes retained for technical context. Historical selections and study paths below are not the public release inventory. Use [current capabilities](capabilities.md), [controllers](controllers.md) and [data](data.md) for supported examples and commands.

A complete sequence now passes independent physical checks and exact action replay:
`fork_handover_20261125_221102_358302`. See full evidence and reproduction (development reference; not distributed).

The user requested a mostly top-down pickup. Approach direction, finger configuration
and receiver grasp are separate choices. There is no verified universal optimum angle
for a G1, W01 and this authored fork in the papers below. Our numeric angles, force
setpoints and acceptance tolerances are local engineering choices and must be measured
in the complete scene.

## Palm orientation correction — 2026-11-25

The selected recording demonstrates physical transfer, but does **not** establish a
human-natural grasp. The previous vertical/±15° trials varied the approach vector,
not the palm-facing orientation. The W01 hand descends with fingers pointing down
and its palm facing sideways. Those are different from an overhand, palm-down grasp.

A saved-state diagnostic now measures the palmar normal separately from travel.
Angle is relative to world down: 0° = palm down, 90° = sideways, 180° = palm up.
It is not an anatomical forearm-pronation angle. In the selected full recording:

| Phase | Measured palm angle | Interpretation |
|---|---|---|
| Robot approach, 0.50–3.00 s | 90.24° mean, 90.01–90.52° range | Sideways palm despite vertical travel. |
| Human retained grasp, 25.18–25.78 s | 106.76° | Sideways with about 16.8° upward tilt. |

Full-record orientation evidence (development reference; not distributed)
and pickup orientation evidence (development reference; not distributed)
bind the scene, states and phase measurements by SHA-256. `scripts/audit_palm_orientation.py`
uses W01 palmar +X, checked against positive index MCP flexion, and a MakeHuman
palm frame from wrist/MCP landmarks. The frozen episodes remain unchanged.

### Human action references inspected before further pose design

| Source | Action/evidence inspected | What it can and cannot support |
|---|---|---|
| [Université Lyon 1, Schabaille/Thiriet: fork and knife grasps](https://anatomie3d.univ-lyon1.fr/ressources-peda/la-main-les-prehensions-les-prises-centrees-comment-tient-on-sa-fourchette-et-son-couteau/) · [video near 3:52](https://www.youtube.com/watch?v=v1EGi9zwDnA&t=232s) | Sampled public video frames, including the tabletop utensil-use demonstration around 3:52–4:06. An occupational therapist explains centered grips. The displayed eating posture provides a qualitative overhand/pronated reference. | Same utensil and human use; supports a palm-down candidate. It is an instructional demonstration, not a population-frequency study or a measured fork-receiving sequence. No exact palm angle is extracted from its 2D frames. |
| [Hussain et al. 2018](https://pmc.ncbi.nlm.nih.gov/articles/PMC5817289/) | Methods and Figure 4 inspected. Six right-handed adults used fork/spoon tasks; participants were instructed how to grasp and kept elbows on the table. Figure 4 depicts a spoon example. | Relevant finger coordination and utensil-use context. Does not measure 3D palm orientation or natural receiving-grasp frequencies. Do not label its spoon figure a fork pickup or copy its finger bend values directly into W01 joints. |
| [Qin, Brawer and Scassellati, RO-MAN 2022](https://scazlab.yale.edu/sites/default/files/files/ROMAN%202022%20handovers.pdf) | Tool-use demonstrations inform task-oriented delivery so the receiver can use the tool with little adjustment. | Supports designing the receiving grasp and delivery pose together, based on subsequent use. Does not supply a universal fork palm angle. |
| [Oechsner et al. 2025](https://www.mmi.ifi.lmu.de/pubdb/publications/pub/oechsner2025influence/oechsner2025influence.pdf), §3.4 | Includes a carving fork presented handle-first in a kitchen setting. Participants pressed a button **instead of taking the object**. | Useful for approach/presentation context; excluded as evidence for receiving-hand orientation or contact transfer. A carving fork also differs from our dinner fork. |
| [HOH official project](https://tars-home.github.io/hohdataset/) and [source repository](https://github.com/Terascale-All-sensing-Research-Studio/HOHDataset) | Human-human handover dataset with grasp labels, comfort ratings and event frames. Current official raw/keyframe access requires a password requested from the authors. | A source for future matched receiving demonstrations, not motion used in this simulation. No exact fork trial has been verified here; no access request or external message was sent. |

### Design consequence

Use an overhand, downward-facing palm as the **next candidate** for this tabletop
pickup; permit modest tilt after checking clearance and the demonstrated functional
grip. Treat receiving separately: approach the exposed handle from above or an
oblique overhand direction, with opposed thumb/finger contact and a wrist posture
that permits subsequent use. This receiver choice is a design inference from tool
use, not a measured receiving-pose optimum. Do not claim that every natural grasp
is palm-down, or that a receiving palm must remain parallel to the table throughout.

For each candidate record approach vector, calibrated palm normal, finger opposition,
contact region, wrist/forearm posture and source action/role. Retarget the fingers
and arm together; rotating only the existing wrist would change contact geometry
and invalidate its grasp/release fit. Recheck swept descent and closure, physical
retention, handle presentation, load sharing, release and retreat. A new pose needs
a new full recording and replay. The existing successful physical baseline is
retained for comparison, with palm-posture validation explicitly pending.

## Research basis

| Primary source | Finding used here | Implementation and limits |
|---|---|---|
| [Cini et al., Science Robotics 2019](https://doi.org/10.1126/scirobotics.aau9757) | Grasp choice and location depend on the receiver's subsequent task. | The robot takes the neck and leaves the functional handle available. This does not prescribe a W01 joint pose. |
| [Ortenzi et al., Frontiers 2020](https://doi.org/10.3389/frobt.2020.542406) | The passer's grasp strategy affects handover performance and the receiver's subsequent use. | Avoid obstructing the receiving handle; evaluate both actors together. |
| [ContactHandover, 2024](https://arxiv.org/html/2404.01402v2) | Rank robot grasps using human contact availability, then choose an accessible delivery pose. | Search candidate orientations against robot IK and human reach. Its visibility/reachability metrics alone cannot certify our physical release/retention requirement. |
| [Costanzo et al., 2021](https://pmc.ncbi.nlm.nih.gov/articles/PMC8138472/) | Reliable release needs receiver intent and load sharing, rather than a pull signal alone. | Receiver closure is object-conditioned; release requires sustained opposing handle contacts and measured upward support. |
| [GRAB / GrabNet, ECCV 2020](https://grab.is.tue.mpg.de/) | Captured whole-body, hand and object motion with contact information can supply human grasp priors. | A candidate data source, not used motion in these trials. Its research license and model dependencies are distinct from the CC0 MakeHuman asset used here. |

## Robot selection

The earlier side-entry pinch had the index already below the fork. Rotating only the
approach vector made it collide during descent. The revised search checks the actual
swept finger meshes against fork, supports, table and the other fingers. The selected
hand starts 10 cm above the grasp, descends with an open aperture, seats the thumb,
then closes the index before lifting. The two physical utensil rests remain explicit
scene fixtures. This is not a bare-table pickup of a flush 3 mm object.

The current successful controller follows minimum-jerk Cartesian references and the
existing rate/effort-limited joint controllers. Normal gripping effort acts through
joint-position offsets computed from the contact Jacobian, following the fork's
observed normal. Thumb/index elastomer contacts use torsional friction (condim4), with
unchanged material friction coefficients. No adhesion, object attachment, object pose
write or external object force is used. Contact parameters are not hardware-calibrated.

Comparable corrected-controller trials:

| Approach | Episode | Pickup result |
|---|---|---|
| Vertical | `fork_topdown_20261125_205908_429369` | Passed independent checks and exact fresh replay; minimum final hold lift 0.11813 m. |
| 15 degrees toward +Y | `fork_topdown_20261125_211507_353203` | Passed the same independent checks and exact fresh replay; minimum final hold lift 0.11812 m. |
| 15 degrees toward -Y | `fork_topdown_20261125_211507_64321` | Failed continuous neck-grip condition. |

This is a local three-direction comparison at one reset, not statistical validation of
an optimum. The vertical example is selected for review because it satisfies the
requested direction and independently verified physical pickup. Its last two seconds
show about 1.14 mm of relative translation and 4.6 degrees of relative rotation.

## Human selection and full sequence

The receiver uses the original MakeHuman skeleton, skinned surface and mesh-derived
convex finger colliders. Grasp candidates are generated from opposing thumb/index
surface points, inserted around the allowed handle region, and rejected if the fork
intersects other body parts. This is geometric optimization plus physical tests, not
visual pose selection and not a captured human demonstration.

The receiving controller moves articulated finger joints smoothly and measures forces
on the actual contacted bones. Its human is kinematic: contact force/impulse and joint
motion limits are simulator diagnostics, not validated human biomechanics. Fixed-pose
and force-feedback variants are retained as failed component tests when they drop the
fork, retain external support, slip to a disallowed region, or exceed the intended
contact conditions. Moving-support probes test only human grip; they cannot count as
robot-to-human handovers.

The integrated controller executes top-down pickup, unsupported hold, handle
presentation, human alignment/closure, measured shared support, robot opening, human
retention and retreat. The first full trial lost the robot's grip during reorientation;
its recording is `fork_handover_20261125_211048_416273`. That failure motivated a smooth
transport reference based on the captured grasp transform and an explicit abort on lost
contact. A full example is eligible for review only after the entire sequence, contact
regions, no-assistance conditions and fresh replay pass independent evaluation.

## Contact and controller experiments

The transport experiments use elliptic contacts with `impratio=10`, following
[MuJoCo's manipulation guidance](https://mujoco.readthedocs.io/en/latest/modeling.html#preventing-slip).
This changes numerical contact impedance, not the material friction coefficients.
NoSlip post-processing remains disabled. Human thumb/index pad compliance is tested
with `solref=[0.005, 1]` and priority 1; it is an explicit local numerical choice,
not a measured tissue property. The selected pickup recording retains its own frozen
model and is not silently relabeled as a run of the changed transport model.

The receiver's open and closed preshapes must both fit within the command envelope.
An earlier 12 mm opening fit used a different index-finger configuration that the
closure controller could not reach. The revised fit bounds joint displacement,
uses a smaller opening, and combines a smooth preshape transition with contact
feedback. A small articulated arm lift is tested as the receiver's load-taking cue.
Release still requires actual opposing handle contacts and measured upward support.

The physical human-finger joint prototypes, moving-support grip probes, and third-finger
geometric searches are development experiments. They are not full handovers and do
not replace the main actor without separate integration and validation. Adjacent
anatomical collision pieces overlap in the source-weight convex decomposition;
actuated prototypes explicitly filter documented wrist/proximal-finger adjacency.
The active receiver remains kinematic, with raw forces and impulses recorded.

## Verified full-sequence selection

The selected sequence uses the vertical pickup, an object-conditioned thumb/index
receiving grasp, a 5 mm load-taking lift, geometric W01 opening, and a screened,
retimed retreat. The human's force-controlled closure is followed by a held finger
posture during load taking and retention. The final full-sequence decision depends
on physical contact and state evidence, not on how the animation looks.

Experimental search sources and candidate sets are archived in
`experiments/fork_grasp_20261125/`; exact executed controller sources are frozen
inside each episode. The task builder routes new manipulation tasks through this
research → feasible candidates → swept geometry → physical execution → replay/audit
sequence. No paper cited here establishes the local numeric angle, joint pose, force
setpoint or a universal optimum for this G1/W01/fork combination.
