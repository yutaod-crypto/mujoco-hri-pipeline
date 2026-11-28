# Repair a trajectory segment

`src/hri_benchmark/checkpoints.py` saves MuJoCo integration state (including velocities,
controls, mocap and solver warmstart), hand/arm/torso filter state, controller phase,
evidence timers, actor clock and observation/contact history. JSON/NPZ payloads carry
hashes and compiled-model identity; no pickle is used.

The first adapter supports the deterministic H1-03 environment and joint plate policy,
not arbitrary reactive humans or learned locomotion. The pinned plate runner does
not automatically save checkpoints. Add calls at phase boundaries in a new study:

```python
from hri_benchmark.checkpoints import save_checkpoint, restore_checkpoint

# env and controller are the study's compatible environment and JointPlateSequence.
save_checkpoint("evaluations/study/checkpoints/before_transfer", env, controller,
                {"purpose": "local transfer diagnosis"})
# Construct a fresh compatible environment and controller before restoring.
restore_checkpoint("evaluations/study/checkpoints/before_transfer", other_env,
                   other_controller, allow_suffix_edit=True)
```

By default the entire trajectory must match. `allow_suffix_edit=True` permits edits
only after the current phase, preserving shared assumptions and prior/current phases.
Editing the current phase needs an earlier checkpoint. Changed model or human timing
invalidates the cache. Restore once to initialize a diagnostic branch, then execute
normal commands without further object/root state writes.

For an old recording, replay its issued controls once, compare all recorded states
and regenerated controller commands, then cache the prefix. Do not infer a physical
checkpoint from qpos alone. Record source hashes, checkpoint time, changed inputs,
local contacts and the exact resumed interval. Parent history remains in its episode.

Screen the changed joining boundary, suffix and retreat. Keep local passes and
failures labeled as diagnostics. After repair, require a complete from-reset trial,
independent audits and fresh replay before replacing a successful example. The
study-specific `scripts/h103_checkpoint_repair.py` expects a prepared study runtime,
geometry admission and attempt ledger; use the SDK when building a new adapter.

`tests/test_checkpoints.py` checks exact restored integration state, identical future
commands/physics, changed-model/configuration rejection, integrity and suffix rules.
These tests do not establish the unfinished arm-posture transfer as successful.

For the floating motor adapter, preserve measured velocity both in the local
position blend and when differentiating that blend. Setting the first velocity
sample to zero can command the wrong braking acceleration near a fixture. Loaded
fingers preserve their calibrated grasp target; unloaded fingers start at actual
pose/velocity. An empty hand should first clear the fixture, then unwind and lower;
forcing the grasp orientation throughout withdrawal can create needless contortions.
The floating trial recorder saves integration checkpoints at every completed phase.
Its local suffix runner recomputes motor commands and restarts local evidence
windows; it does not restore the anchored SDK's controller/filter payload. The
public floating launcher requires matching prepared-study input fingerprints and
the same pinned runtime. Use a separately reviewed development study when changing
controller code. Exact issued-command replay and a complete from-reset execution
remain separate requirements for every admitted repaired example.
