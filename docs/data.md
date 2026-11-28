# Recorded examples and data

`examples/manifest.json` is the download index. Each archive and extracted file has
a SHA-256 hash. Original evidence is preserved, including source snapshots and
historical absolute filenames. The portable replay adapter resolves only asset
paths inside this clone in a temporary scene; it never modifies the archive.

| Alias | Scope | Mounted camera archive |
|---|---|---|
| `fork_handover` | Complete standalone fork handover | Yes |
| `fork_x_3mm` | Fork reset +3 mm X | No |
| `fork_x_20mm` | Fork reset +20 mm X | No |
| `fork_yaw_2deg` | Fork reset +2 degrees yaw | No |
| `fork_yaw_15deg` | Fork reset +15 degrees yaw | No |
| `cup_collection` | One cup to cart | Yes |
| `cup_x_3mm` | Cup reset +3 mm X; no video export | No |
| `plate_clearing` | Wait, left pickup, right takeover, cart placement | Yes |

Use `python scripts/fetch_examples.py ALIAS` for core evidence, adding `--cameras`
for the optional camera archive. It rejects changed archives, unexpected members,
path traversal and attempts to overwrite modified local evidence. Approximately
1.68 GB of compressed data is available in the release, separate from Git history.

Core recordings include scene/model configuration, source snapshots, declared reset,
pre-action state and issued commands, terminal state, event/contact evidence and
reports. File schemas differ by adapter: inspect `metadata.json`, HDF5 dataset names
and each episode's configuration before training. Typical state fields are `time`,
`qpos`, `qvel`, `mocap_pos`, `mocap_quat` and pre-command actuator controls. Plate
recordings also include `actions.json`, `measurements.json`, `oracle.jsonl.gz` and
the complete 1 kHz `physics_audit.jsonl.gz`. Units are SI; joint angles are radians.

The three cameras are `robot_head`, `left_wrist`, `right_wrist`. Exports contain RGB,
optical depth, segmentation and calibrated intrinsics/extrinsics on a common clock.
Fork nominal exports are 640×480 at 5 Hz; dining exports use their recorded camera
metadata (nominal cup uses 10 Hz). Camera streams are not available for every reset.
State/action records and physics contacts have separate higher-rate timestamps.
Do not infer a camera frame at every control step.

Current-state oracles expose robot/object poses, velocities, geometry identities,
contacts, camera transforms and relevant occupancy. Private future human schedules
must remain separate from agent observations. A state-oracle baseline uses privileged
current ground truth and should not be reported as an RGB-only agent.

Verification reports copied into `examples/ALIAS/` are inspectable without the large
downloads. Three principal examples were additionally replayed after relocation;
see [release_validation.json](release_validation.json). Variation evidence comes
from its original independent replay/audits; it was not all rerun during packaging.
Videos preserve recorded time; poster/MP4 encoding details are in
`docs/media/encoding.json`. The plate MP4 adds 0.06 s of final-frame padding.

The selection contains successful development cases, not the full attempt ledger or
a benchmark success-rate evaluation. Human visual acceptance remains pending. No
single recording completes the entire multi-batch H1-03 manual task.

## Floating-base plate data

The separate `floating-plate-v1` release contains the complete one-plate bimanual
cycle. Use `python scripts/fetch_floating_plate.py --cameras`, then
`./scripts/run.sh scripts/replay_floating_plate.py demonstrations/floating_plate_v1 episode --relocate-assets`.
Its motor-control recording differs from the earlier anchored schemas.
See [the floating guide](floating_plate.md) and
[download manifest](../examples/floating_plate_v1/download.json).
