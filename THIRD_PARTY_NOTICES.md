# Third-party assets and provenance

The MIT license covers original project code, not a relicensing of bundled upstream files.

| Material | Upstream | License and local notice |
|---|---|---|
| Unitree G1 MJCF and meshes | [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/main/unitree_g1) | BSD-3-Clause, [Unitree notice](assets/vendor/g1/unitree_g1/LICENSE) |
| Sharpa W01 MJCF, meshes and firmware joint-limit tables | [Sharpa](https://github.com/sharpa-robotics/sharpa-urdf-usd-xml) | Apache-2.0, [notice](assets/vendor/sharpa/LICENSE.txt), [full license](assets/vendor/sharpa/APACHE-2.0.txt) |
| Human base mesh, rig, weights and morph targets | [MakeHuman](https://github.com/makehumancommunity/makehuman) | Used assets CC0, [asset notice](assets/vendor/makehuman/LICENSE.ASSETS.md). MakeHuman's application license is separately retained in LICENSE.md; this package does not redistribute the application. |
| Clothing, shoes, eyes and hair | [MakeHuman system assets](https://static.makehumancommunity.org/assets/assetpacks/makehuman_system_assets.html) | CC0, [file manifest](assets/vendor/makehuman_appearance/system_assets/manifest.json) |
| Wood and fabric textures | [Poly Haven](https://polyhaven.com/license) | CC0, [source URLs and hashes](assets/vendor/polyhaven/manifest.json) |

Exact upstream revisions and SHA-256 hashes are retained in vendor manifests and
`configs/bundled_assets.json`. Upstream files are unmodified. Generated scenes
compose the models, add robot cameras, use an anchored base and gravity compensation,
and apply the contact/controller configuration declared in each episode.

MakeHuman meshes are skinned for rendering and partitioned into approximate
per-bone convex collision geometry. Clothing is skinned geometry, not cloth
dynamics. Synthetic body profiles reuse one source topology and do not establish
diverse real-person coverage. Human-Robot Gym's inspected SMPL-derived meshes are
not part of this release.

Procedural furniture, task objects and generated decorative patterns are authored
by this project. The dining layout was inspired by a user-supplied photograph;
the original photograph and its pixels are not included. Files named
`wood_photo.png` and `fabric_photo.png` derive from the attributed Poly Haven
materials, not the user's photograph. The private 32-task PDF is not included.

The task-builder workflow was adapted from the owner's robosuite-task-builder
and revised for standalone MuJoCo HRI. Upstream publishing scripts and private
workspace instructions are not distributed. RoboCasa and human-action papers
are research references, not claims that their controllers or datasets are bundled.
