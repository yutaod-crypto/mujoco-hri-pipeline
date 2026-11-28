# Scene, robot and human sources

See [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md) for licenses and local license
files. Vendor manifests pin revisions and hashes; bootstrap checks the bundled files.

| Asset | Source | Use |
|---|---|---|
| Unitree G1 | [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/main/unitree_g1) | Anchored robot, upstream mesh assets |
| Sharpa W01 | [Sharpa official models](https://github.com/sharpa-robotics/sharpa-urdf-usd-xml) | Both articulated dexterous hands |
| Human body, rig, weights and morphs | [MakeHuman](https://github.com/makehumancommunity/makehuman) | CC0 assets; male/female morphs and synthetic size profiles |
| Clothing, hair, eyes and shoes | [MakeHuman system assets](https://static.makehumancommunity.org/assets/assetpacks/makehuman_system_assets.html) | Skinned garment meshes; no cloth dynamics |
| Wood and fabric textures | [Poly Haven](https://polyhaven.com/) | CC0 photographed material textures |

The dining room was authored from a supplied reference photo: teal walls, divided
window, wood table/chairs, rug and vases. Dimensions are estimates adapted to robot
reach. The original photo pixels are not distributed. Furniture is procedural;
this is not a reconstructed real-room digital twin.

[RoboCasa](https://arxiv.org/abs/2406.02523) informed the separation of real-world
layout references, fixture dimensions, assets/materials and task logic. This project
uses its own scene builders and native MuJoCo rendering, not the RoboCasa asset
library. [Scene references](scene_references.md) records the specific distinctions.

Human actions are locally authored joint trajectories and event-conditioned grasp
responses. Receiving, reach/hold, withdrawal/re-entry and dining motions are present;
they are not imported motion capture. Bodies share source topology and morphs, so
they are not independent scanned identities or a validated population sample.

Body-region collision meshes are convex hulls from bone-associated skin vertices.
Visible skin and garments deform separately. `contact_metrics.py` measures contact
force, impulse, duration, location and region on these approximations at physics
rate. These are kinematic actors; solver loads are not calibrated tissue pressure,
injury risk or dynamically balanced human behavior. Geometry audits are necessary
because missing force records do not prove separation from fixed furniture.

[Human-Robot Gym](https://github.com/TUMcps/human-robot-gym),
[Human-Robot Animations](https://github.com/JakobThumm/human-robot-animations),
[HumEnv](https://github.com/facebookresearch/humenv) and
[SMPLSim](https://github.com/ZhengyiLuo/SMPLSim) were considered as alternatives.
They are not imported runtime dependencies. SMPL-derived bodies are not bundled;
model and motion licenses need checking independently before adding them.

The head-plus-two-wrist arrangement follows the options documented in
[Unitree XR Teleoperate](https://github.com/unitreerobotics/xr_teleoperate/blob/main/Device.md).
Virtual mount extrinsics are recorded but have not been validated against physical
W01 brackets. Background diner forks may be attached incidental props with a posed
grasp and collision geometry; task objects remain free and unattached.
