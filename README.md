# MuJoCo HRI Pipeline

An agent-assisted workflow for building human–robot interaction scenes, scripted actions and auditable demonstration data with **Unitree G1 + Sharpa W01 hands** in MuJoCo.

This release includes the actual scene builders, robot and human controllers, task definitions, collection tools and validators. It includes **eight selected anchored examples and one complete floating-base plate cycle** across three manipulation families. Humans are scripted and kinematic. The complete multi-batch H1-03 dining task and walking are not implemented. These are selected development successes, not benchmark success-rate estimates.

## Complete floating-base one-plate cycle

[![Floating-base plate collection](docs/media/floating_plate.jpg)](docs/media/floating_plate.mp4)

**66.06 s, continuous from reset**, including **17.96 s** waiting for observed
human clearance. Left pickup → right support → bimanual cart placement → release →
both arms lowered to nearby clear rest poses. Moving diners share the simulation clock. The pelvis is free,
feet supply support, and original motor limits remain active. No task-object attachments,
sticky fingertips, object pose writes or robot gravity compensation.

Independent physical checks, recorded human checks and fresh issued-command replay
pass. This adds **bimanual placement**, not right-only takeover, walking or the
complete multi-batch H1-03 task. Naturalness remains for visual review.

[Controller and reproduction](docs/floating_plate.md) ·
[Evidence and data](examples/floating_plate_v1/) ·
[Three mounted cameras](docs/media/floating_plate_cameras.mp4) ·
[Task-independent planning/repair tools](docs/manipulation_pipeline.md)

## Watch the anchored examples

Click a preview to open the complete MP4 recording. The videos preserve the simulation clock; the plate example includes the observed wait.

| Fork: pick up the neck, offer the handle | Cup: collect and place on cart | Plate: wait, left pickup, right takeover, cart |
|---|---|---|
| [![Fork handover](docs/media/fork_handover.jpg)](docs/media/fork_handover.mp4) | [![Cup collection](docs/media/cup_collection.jpg)](docs/media/cup_collection.mp4) | [![Bimanual plate clearing](docs/media/plate_clearing.jpg)](docs/media/plate_clearing.mp4) |
| **23.78 s** · complete standalone handover | **15.00 s** · one cup component | **50.90 s** · one plate component, including **17.96 s** observed wait |
| [Physical + human checks](examples/fork_handover/) | [Physical + replay checks](examples/cup_collection/) | [Physical + coordination + human checks](examples/plate_clearing/) |

[The labeled video gallery](review.html) can be opened locally after cloning (GitHub displays its HTML source). It also shows fork resets of **+3 mm X**, **+20 mm X**, **+2° yaw**, and **+15° yaw**. A **+3 mm cup reset** has verified state/action data but no video export. These are selected development cases, not a statistical success-rate claim. Visual acceptance remains pending.

No robot fingertip adhesion, task-object attachment, object teleportation or inflated friction is used in these examples. The diners' incidental forks may be attached for background animation; their role is declared and their collision geometry remains active.

## Earlier isolated floating-base reach experiment

[![Floating-base reach](docs/media/floating_reach.jpg)](docs/media/floating_reach.mp4)

A **13-second in-place reach and return** now runs with an unactuated pelvis,
real foot support and no robot gravity compensation. Balance, position tracking
and exact command replay pass; measured shoulder yaw peaks at **3.8°**.
**The pregrasp orientation remains 17.6° off**, so this is not a floating-base
pickup or a grasp-ready result. Diners are fixed for this isolated test.

[Measured evidence and retained failures](examples/floating_reach_v1/) ·
[Controller, reusable commands and current-state repair](docs/floating_reach.md)

## Earlier arm-motion comparisons

[![Shoulder/elbow transport comparison](docs/media/reach_planning.jpg)](docs/media/reach_planning.mp4)

The earlier **local pickup study** uses shared shoulder/elbow transport with overlapping
wrist alignment. Pregrasp elevation falls from **96° to 62°**, and approach time
from **6.26 s to 5.40 s**. Pickup and exact command replay pass. The priority is a
comfortable shoulder/elbow route; wrist motion remains available for alignment.
Joint acceleration was still higher. That anchored study did not complete the
later transfer/withdrawal; the floating example above is a separate added strategy.

[Measured comparison](examples/reach_planning_v1/) ·
[Reusable arm planning commands](docs/arm_planning.md) ·
[Package verification](docs/arm_planning_validation.json)

<details>
<summary>Earlier palm/elbow-route experiment: shorter route, excessive wrist bend</summary>

[![Previous vs new pregrasp reach](docs/media/motion_comparison.jpg)](docs/media/motion_comparison.mp4)

New paired data starts from the same state and compares **approach + physical pickup**.
The hand path falls from **60.3 cm to 17.6 cm**, but wrist bend rises from **41° to 80°**
and the reach takes **3.7 s longer**. Pickup and exact control replay pass; this is
**not an overall naturalness improvement or a replacement full-task controller**.
The eight verified baseline examples above remain unchanged.

[Measured comparison and download commands](examples/motion_design_comparison_v1/) ·
[Designing palm/elbow routes before IK](docs/motion_design.md) ·
[Package verification](docs/motion_comparison_validation.json)

</details>

## Install and run

Tested on Linux with Python 3.14 and MuJoCo 3.9.0. Editable installation is required because the builders use this repository's assets and task files. The pinned versions reproduce the tested environment; other compatible versions are not covered by the recorded replay evidence.

```bash
git clone https://github.com/yutaod-crypto/mujoco-hri-pipeline.git
cd mujoco-hri-pipeline
python3.14 -m venv .venv
source .venv/bin/activate
pip install -e '.[dev,review]' -r requirements-tested.txt
python scripts/bootstrap.py
./scripts/run.sh scripts/fork_example.py validate
./scripts/run.sh -m pytest tests -q
```

Bundled assets retain their upstream licenses and hashes. Bootstrap verifies them and expands portable scene templates; no separate robot asset download is required. For headless rendering use `MUJOCO_GL=egl`; minimal Ubuntu machines also need `libegl1`, `libegl-mesa0` and `libgl1-mesa-dri` installed. For physics-only runs without graphics libraries, use `MUJOCO_GL=disable`. `HRI_PYTHON` can select a different interpreter.

Run the scripted controllers:

```bash
# Bounded planning, fresh execution, replay and physical/human audits.
MUJOCO_GL=egl ./scripts/run.sh scripts/run_example.py fork --no-render

# One cup trial followed by issued-command replay if physical checks pass.
./scripts/run.sh scripts/run_example.py cup

# One plate trial using the separately versioned, verified controller.
./scripts/run.sh scripts/run_example.py plate
```

Each invocation records a new attempt. A plate run must also pass replay, coordination and recorded human-motion checks before entering a successful review; see [controller commands](docs/controllers.md). The plate controller retains the wrist-heavy motion shown in the verified video. The new floating-base bimanual example has its own commands and reference; it does not replace this anchored controller.

## Download and replay the recorded examples

Large data lives in the [v0.1.0 GitHub release](https://github.com/yutaod-crypto/mujoco-hri-pipeline/releases/tag/v0.1.0), outside Git history. Downloads verify archive and per-file SHA-256 hashes. Camera data is optional.

```bash
python scripts/fetch_examples.py fork_handover
./scripts/run.sh scripts/replay_example.py fork_handover

python scripts/fetch_examples.py plate_clearing --cameras
./scripts/run.sh scripts/replay_example.py plate_clearing

python scripts/fetch_examples.py cup_collection
./scripts/run.sh scripts/replay_example.py cup_collection
```

Replay creates a fresh simulator and applies the recorded commands with the archived runtime. It does not play back saved joint positions. Asset filenames are relocated in a temporary MJCF copy; original evidence remains unchanged. [Data formats, example IDs and limitations](docs/data.md) explain the available exports.

## Use with your own coding agent

Point your agent at [AGENTS.md](AGENTS.md) and the [HRI task-builder skill](.agents/skills/hri-task-builder/SKILL.md). The same skill is available through `.claude/skills/hri-task-builder`. No API key or specific agent vendor is required by the simulator.

Example request:

> Read AGENTS.md and the HRI task-builder skill. Build a table-clearing scene from my reference photo. Put two clothed diners opposite each other and the G1 at the side. Use a free blue plate, require observed arm-path clearance before pickup, and retain physical contact/load evidence. Start with one manipulation component and a two-trial budget. Use existing scripted controllers where their assumptions match. Save checkpoints near phase boundaries, retain failures, and promote only a complete audited execution.

The agent authors scene configuration and code; this is not an automatic image-to-3D reconstruction service or a universal natural-language policy generator.

For new arm tasks, agents can use the shared [arm request schema and CLI](docs/arm_planning.md):

```bash
./scripts/run.sh scripts/arm_motion.py plan examples/arm_requests/reach.json --output experiments/arm_proposal
./scripts/run.sh scripts/arm_motion.py sample experiments/arm_proposal/plan.json --time 1.0
```

The request names the robot's joints, reference posture, goal frame, finger shape
and collision partners. The same API handles reaching, empty-hand retreat and an
isolated palm flip. These commands produce proposals and actuator targets; task
controllers retain contact/support gates and physical validation. The shipped small
arm requests are regression examples, not additional successful manipulation tasks.

## How scenes and actions are constructed

```mermaid
flowchart LR
    A[Reference photo or online scene references] --> B[Metric scene and task contract]
    B --> C[Robot, human meshes and collision geometry]
    C --> D[Initial object state to goal and grasp frames]
    D --> E[Posture selection, hand and elbow routes, coordinated joints]
    E --> F[Geometry and contact screening]
    F --> G[Event-gated physical execution]
    G --> H[Independent audits and fresh command replay]
    H --> I[Curated video and state/action/camera data]
    G --> J[Failure diagnosis and checkpoint repair]
    J --> F
```

1. **Reference and layout.** Ask for a scene picture first. If none is provided, search for realistic scene photographs and primary dimensional references. Record scale assumptions, furniture dimensions, task regions and asset provenance. Use contrasting task objects, physical support surfaces, and views from the head and both wrists. The included dining room uses procedural furniture, photographed CC0 materials and clothed MakeHuman actors; it is not a scanned reconstruction.
2. **Task and object states.** Define initial object pose, intended final pose/owner/support, permitted contacts, protected objects, human contribution, ordering and retreat. Separate task objects from incidental background props.
3. **Grasp and full path.** Plan grasp points and normals in object coordinates, choose compatible whole-arm postures, then design hand and elbow routes before fitting joints and fingers. Check palm direction and approach against human-action references. Screen pickup, loaded carry, handover, placement and withdrawal together. IK reachability alone does not establish grasp retention or collision-free execution.
4. **Scripted control and coordination.** Use interpolated, rate-limited actuator commands and observed-state feedback. A shared simulation clock drives both actors. Clearance and sustained contact/load evidence trigger transitions; elapsed time or an animation finishing cannot establish success.
5. **Repair efficiently.** Diagnose the first failed segment. Restore a compatible checkpoint with velocities, control filters, actor clock and evidence timers, then test the affected continuation. A local pass is a diagnostic. Final admission still requires one full execution from reset, independent audits and fresh replay.
6. **Collect only validated data.** Archive all attempts locally, including failures. Export accepted examples with states/actions, object and actor poses, contact forces, event timing and calibrated cameras. Tune pauses only after physical validity, preserving necessary clearance/support dwell.

[Shared manipulation tools](docs/manipulation_pipeline.md) · [Detailed authoring workflow](docs/workflow.md) · [Scripted controllers](docs/controllers.md) · [Human and asset provenance](docs/assets.md) · [Current capabilities](docs/capabilities.md)

## What is implemented

| Capability | Release status |
|---|---|
| Fork pickup, handle-first human transfer, release and retreat | Verified standalone example; bounded reset collection available |
| Cup pickup, cart placement, release and retreat | Verified component, nominal and +3 mm X |
| Wait for human clearance, left plate pickup, right takeover, cart placement | Verified component |
| MakeHuman male/female bodies, clothing and parameterized body profiles | Implemented; profiles share source assets, not independent scanned identities |
| Scripted receiving/dining and anatomical arm checks | Implemented; no motion-capture or population naturalness claim |
| Three mounted cameras and current-state planning oracle | Implemented; export availability varies by example |
| Human contact force, impulse, duration and body-region logging | Implemented on approximate kinematic collision hulls |
| Checkpoint save/restore and compatible suffix repair | Shared state/velocity tools; repaired floating one-plate cycle passes continuous execution and replay |
| Small agent-assisted improvement loop | Implemented frozen-criteria/budget harness; no model training or autonomous recursive code generation |
| Shoulder/elbow transport, wrist alignment and lowered idle arms | Shared tools and complete floating bimanual example; visual naturalness remains under review |
| Full cup + two plate batches + physical human return | Not implemented as one verified episode |
| Floating in-place loaded balance | One complete plate cycle verified; no walking or mobile co-carry |
| Walking and moving around the cart | Not implemented |

The runtime scripts and research controllers are experimental, not hardware-ready control. Solver contact forces are not calibrated tissue pressure or injury estimates. See [release verification](docs/release_validation.json) for the checks run for this package.

## License and attribution

Original project code is MIT licensed. Third-party assets and files keep their own licenses: Unitree G1 BSD-3-Clause, Sharpa W01 Apache-2.0, and the used MakeHuman/Poly Haven assets CC0. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). The original reference photograph and private benchmark manual are not redistributed. RoboCasa informed the scene-authoring approach; its code/assets are not silently presented as part of this implementation.
