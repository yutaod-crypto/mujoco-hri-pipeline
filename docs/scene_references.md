# Scene reference policy

> Research/development notes retained for technical context. Historical selections and study paths below are not the public release inventory. Use [current capabilities](capabilities.md), [controllers](controllers.md) and [data](data.md) for supported examples and commands.

For a new task, use a supplied scene photo first. If none is supplied, request one
once and continue independent work; when none is provided, search online for actual
comparable settings and dimensional references. Preserve source information,
estimates and task adaptations in the scene manifest.

H1-03 now uses the dining-room photo supplied on 2026-11-26. See
[its reference manifest](../configs/scenes/h1_03_reference.json),
scene preview (development reference; not distributed), and
[builder workflow](../.claude/skills/hri-task-builder/references/scene-reference-workflow.md).
The workcell references below describe the earlier fork scene.

# Workcell v1: references and implemented geometry

This is an original, reference-informed commercial prep island, not a reconstruction
of a particular photographed room. No dimensions of the user's real room were supplied.
The source references were checked on 2026-11-25.

| Primary reference | What informed this scene | What the model actually implements |
|---|---|---|
| [True Food Prep catalogue, pp. 2–3](https://www.truemfg.com/wp-content/uploads/2025/02/Food-Prep.pdf) | Stainless enclosure, cutting board, pan rail, casters, two-door arrangement; dual-sided access | 1.23 m cabinet width, 0.64 m top depth, separate pan bottoms/walls/rims, cutting board, handles, caster assemblies |
| Same manufacturer catalogue | 299 mm cutting-board depth and nominal 175 × 159 × 102 mm sixth-size insert pans | 310 mm cutting-board depth; approximately 160 × 190 × 72 mm open trays, deliberately simplified |
| [RoboCasa paper](https://arxiv.org/abs/2406.02523) and [project](https://robocasa.ai/) | Real-world design references, standard dimensions, interactive fixtures and diverse assets/materials | Separates robot/actor, metric fixture construction, material generation and task objects |
| [RoboCasa scene documentation](https://robocasa.ai/docs/build/html/assets/scenes.html) | Layout and style are separate; newer layouts come from real home listings | One custom commercial layout and one material style; this is not the full RoboCasa asset library |

The manufacturer’s cabinet height includes its closed lid and excludes casters in the
cited table. It is **not** used as a countertop-height measurement. Our worktop is
0.835 m, with a cutting surface at 0.849 m, deliberately adapted to this anchored G1
workspace. This departure is recorded rather than presented as a product replica.
The real product has recessed pans; this example uses removable above-counter trays.
The cabinet and shelves are fixed, not articulated. Refrigeration is not simulated.

Scene contents: stainless prep island, separate cabinet door/handle geometry, toe kick,
casters, five open ingredient trays, food distractors, back counter, tiled splashback,
two shelves, storage jars, stacked plates, cutting board and three-shelf supply cart.
Materials are original deterministic procedural textures. Geometry remains a mixture
of analytic primitives assembled into detailed fixtures; it is not a scanned mesh or
photorealistic digital twin. MuJoCo's native renderer is used for both preview and data.

For a measured real-room match, replace this layout from tape/laser measurements or
calibrated multi-view imagery, reconstruct/retrieve each fixture separately, verify
collision openings and camera intrinsics/extrinsics, and compare rendered landmark
reprojections to photographs. Visual similarity alone does not establish correct
contact geometry, mass, friction or robot reach.

Related primary work: [ACDC / digital cousins](https://digital-cousins.github.io/)
retrieves functionally similar assets from images; [URDFormer](https://urdformer.github.io/)
predicts articulated scene descriptions; [RE3Sim](https://re3sim.github.io/) combines
real-scene visual reconstruction with simulation. These are useful reconstruction
references, not drop-in MuJoCo dependencies already installed here.

# Human assets

The active actor uses [MakeHuman](https://github.com/makehumancommunity/makehuman),
revision `a8bc2d54ff0ac92e78ff71431b1023eda42bf482`: original body vertices, body faces,
skeleton joint locations and skin weights. The mesh, rig and weights are CC0 assets;
source hashes and original license documents are under `assets/vendor/makehuman`.
No MakeHuman application code is imported. Helper geometry is excluded. New recordings retain 54 bones, including 30 finger bones; legacy records retain 24.
Skin weights follow the retained rig and used by MuJoCo's deformable-skin renderer.
Anatomical collision proxies are separately named and hidden in normal RGB views.
Garments are material regions on the fitted skin, not simulated cloth. Facial articulation is absent. Finger bones are retained, but object-conditioned grasp
control remains missing. Six synthetic stature/width profiles vary the same base mesh.
New collision pieces are convex hulls derived from each bone's source skin vertices.
See [human_and_camera_sources.md](human_and_camera_sources.md) for the updated source
catalog, contact measurements and camera mounting references.

[Human-Robot Gym](https://github.com/TUMcps/human-robot-gym) is the closest existing
robosuite HRI environment and provides human animation integration. Its mesh subset
was inspected locally. The package metadata says MIT, but separate permission for
its SMPL-derived mesh assets was not established; those meshes are **not used** in
the active scene. [Human-Robot Animations](https://github.com/JakobThumm/human-robot-animations)
is a motion source to evaluate with a skeleton-retargeting adapter.
[HumEnv](https://github.com/facebookresearch/humenv) and
[SMPLSim](https://github.com/ZhengyiLuo/SMPLSim) are alternatives when licensed SMPL
assets are available. They should not be treated as supplying unrestricted SMPL bodies.

The current human performs a deterministic, smooth, joint-space reach/dwell/withdraw
clip. Joint centres and skin deformation stay connected. It is a **kinematic actor**,
not a dynamically balanced person; its forces are simulator contact outputs, not
validated human biomechanics. Scripted actions are appropriate for repeatable H1
occupancy/yield tests. H2/H3 need object-conditioned transitions and release/support
checks; simply playing an animation is insufficient. Future behavior variation belongs
in a private actor configuration, not the current-state agent oracle.
