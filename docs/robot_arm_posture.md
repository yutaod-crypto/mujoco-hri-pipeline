# G1 arm posture in manipulation

> Research/development notes retained for technical context. Historical selections and study paths below are not the public release inventory. Use [current capabilities](capabilities.md), [controllers](controllers.md) and [data](data.md) for supported examples and commands.

The requested preference is coordinated shoulder/elbow placement with smaller wrist
bending. G1's axial wrist-roll joint is kept separate: it acts along the forearm,
and should not be interpreted as lateral wrist bending. Its elbow encoder zero
also differs from geometric straightness. `scripts/audit_robot_posture.py` measures
shoulder–elbow–forearm geometry as well as all seven joint trajectories.

The selected `h103_obstructed_plate_v3` recording is physically verified but still
has the excessive wrist bending the user identified: left pitch reaches 75.88°,
left yaw 91.81°, and right yaw −91.50°. Its geometric elbow bend is approximately
0.79–77.40° on the left and 21.99–37.47° on the right. These geometric proxies are
not a human-anatomy calibration. The original motion remains selected; no improved
motion is claimed yet.

## Bounded posture study

`experiments/h103_arm_posture_v1` stores the measurements, finite searches, contact
fits, full candidate path and rejection evidence. `arm_posture.py` supplies separate
pitch/yaw bounds, continuity/preference residuals, explicit elbow-swivel degeneracy,
and per-hand plate-frame grasp transforms. The local preference is 30°, with a
45° pitch/yaw candidate limit; these are engineering choices, not human joint
limits or safety standards. The offline planner fits physical left and right hand
references independently rather than mirroring a single palm template.

A receiver arm/finger fit reduced yaw to −31.45° with maximum contact-point error
0.885 mm. That pose did not establish a complete solution. The subsequent complete
candidate had 55 IK-error samples and 3,126 penetrating contact samples during
pickup/cart approach, including a 38.76 mm cart intersection. A bounded revision
that required hand/support-plane clearance lost the receiver's finger contacts
(maximum 27.15 mm error). Both are rejected. Zero new physics trials or replays
were spent; the old verified example and all failure records remain unchanged.

The next fit must jointly satisfy pickup, shared transfer and cart-placement
contacts and support clearance before selecting the hand pose. Then check continuous
shoulder/elbow configuration, full robot/torso/inter-arm/human/utensil geometry,
force reserve, measured motion and load transfer. Do not clamp an executed wrist
trajectory after planning: that moves the hand away from its required contact.

## Research basis and limits

[Arm posture in reach-to-grasp](https://pubmed.ncbi.nlm.nih.gov/28265688/) reports that
both arm swivel and forearm supination contribute to grasping. It supports treating
whole-arm posture as part of grasp design, not a claim that the wrist is always fixed.
[HL-IK](https://arxiv.org/html/2509.20263v3) uses an elbow prior alongside end-effector
and smoothness objectives. This project currently uses engineering constraints;
it does not use that paper's learned prior or establish motion-capture imitation.
[SEW parameterization](https://arxiv.org/html/2307.13122v2) explains redundant-arm
swivel parameterization and its singularities; a nearly straight arm requires an
explicit degeneracy check.

## Food placement correction

New scenes use five massless, collision-disabled food ellipsoids under each active
plate body. Their XY centroid is zero in the plate frame and their bottoms meet
the central plate surface. Layout translations and rotations therefore cannot
leave food at obsolete room coordinates.

Archived physics scenes/states remain immutable. `dining_food.FoodPresentation`
corrects only the ten old noncontact visual transforms in the exporter's private
rendering data, after forward kinematics. Video, RGB, depth and segmentation use
the same correction; `presentation.json` and render metadata record the bindings.
The raw archived oracle describes the original simulation and remains unchanged.
This decorative food has no ingestion, utensil or particle dynamics.

The corrected selected media is available in `review.html#h103-bimanual`.
The legacy-food binding audit passes all 2,545 state samples; a separate
`food_visual_ground_truth.h5` provides position and rotation at 50 Hz. Original
media is preserved under the episode's `presentation_archive_v0` directory.
All 175 project tests pass after these changes. The full multi-batch H1-03 task
and a verified wrist-posture replacement remain incomplete.


## Whole-body positioning and unused arms

The requested policy keeps wrist pitch/yaw available. Prefer torso, shoulder and
elbow motion for major positioning; use the wrist for fine alignment and remaining
reach. A wrist preference is a cost, not a requirement to lock the wrist. The 45°
band in the current experiment is a candidate-specific comparison target, not a
universal hardware or human limit. A larger wrist range may be proposed when it
improves the complete feasible path, subject to the same contact, collision,
retention and motion checks. Keep forearm axial roll separate in the audit.

Each arm needs an explicit role: manipulating, preparing to receive, withdrawing,
or idle. Idle arms should lower and retreat to a nearby clear pose. They need not
hang fully beside the body. Choose the pose together with its connecting path;
a clear endpoint does not establish a clear reset, withdrawal or rejoining motion.
Check both humans, held utensils, protected dishes, table/cart geometry, the other
arm and robot self-collision throughout those transitions. Raising an idle arm
for the next action can overlap compatible manipulation once its path is clear.
Donor withdrawal still requires measured receiver support and release evidence.

Waist yaw, pitch and roll move the unused arm as well as the active arm. Include
both arms in every body-turn check. Keep a safe final orientation when returning
to the original orientation would cross a diner or object. An episode reset is a
declared initial condition; a reset movement within an episode must use actuators
and pass the same path checks. Do not silently teleport back to an idle pose.

`experiments/h103_arm_posture_v2/motion_contract.json` records these requirements.
Its isolated runtime adds rate-limited waist pitch/roll and per-hand grasp frames.
The current whole-path geometry proposal uses all three waist axes, lowered and
withdrawn idle poses, and active wrists. Its final turn back toward the diners was
rejected after the timed utensil audit; the candidate now finishes facing the cart.
Physical verification is still in progress. The production controller and selected
review remain the previously verified component until the new motion passes.
The robot base is anchored, so these tests do not validate standing balance,
leg repositioning or walking.


## Cart-side repositioning

The user permits moving the robot to another side of the cart when this yields a
clearer placement and withdrawal. Consider a nearby arm/torso adjustment and a
different valid cart support sector, then a different base pose if the platform
can execute it. Plan the approach and exit together with both arms, the held dish
and feet. Reobserve the humans before entering the route and before placement;
a moved base endpoint alone does not prove a clear or stable transit.

The current anchored model cannot execute this option. Do not move the root or
cart by state writes during an episode. A floating-base extension needs a compatible
locomotion controller, balance/foot-contact evidence and retained grasp under
transport, followed by a fresh control replay. Record base state, foot wrenches,
object contacts and the selected approach in ground truth.

Potential starting points are Unitree's [G1 MuJoCo deployment configuration](https://github.com/unitreerobotics/unitree_rl_gym/blob/main/deploy/deploy_mujoco/configs/g1.yaml)
and [G1 29-DoF sim-to-sim workflow](https://github.com/unitreerobotics/unitree_rl_lab).
These are research leads, not integrated controllers. The W01 hands, carried plate
and modified arm poses change the deployment conditions and require validation.


The first v2 physical trial exposed a geometric-screen mismatch: its unused ring
and little fingers touched at 23.50 s during approach. The screen had tolerated
up to 0.5 mm penetration. Admission now rejects any forbidden penetration. A wider
finger spread was rejected for table interference; the subsequent curl-and-spread
repair passes the complete timed geometry screen and a regression that detects
the old small overlap. The second physical trial is still pending; the repair is
not a successful grasp claim.
