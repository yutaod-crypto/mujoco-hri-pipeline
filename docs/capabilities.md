# Release scope

The release contains eight selected verified recordings and three supported scripted
manipulation adapters: fork handover, cup collection and bimanual plate clearing.
The nominal examples passed fresh command replay after relocation. Automated
verification and human visual acceptance are distinct; the latter remains pending.

The plate example waits for a measured human-path clearance window, uses the left
hand for pickup, transfers load to the right, and places the plate on the cart.
Its baseline is still wrist-heavy. A later whole-transfer development recording
passed physical/replay checks but retained side swings and stretches. The latest
[paired local approach/pickup study](../examples/motion_design_comparison_v1/) uses
explicit hand/elbow routes: the palm path is shorter, but the wrist bends more and
the motion is slower. Local pickup and replay pass; neither the full route proposal
nor an overall naturalness improvement is verified. The pinned controller remains
unchanged and the comparison is labeled separately from the successful-task gallery.

The checkpoint SDK supports exact deterministic plate continuation and rejects
incompatible model, human configuration or trajectory changes. Its tests verify
state and subsequent command/physics equivalence. The pinned example runner does
not automatically create checkpoints: callers must add saves at phase boundaries
using the SDK. The study-specific checkpoint CLI requires a prepared runtime and
admission ledger; it is not a one-command repair agent.

The newer [shared arm planning API](arm_planning.md) supports free reach, empty-hand
retreat and isolated axial roll through explicit seven-joint robot mappings. The
plate adapter uses its posture-conditioned IK and overlapping shoulder/elbow/wrist
reference. A [new local pickup](../examples/reach_planning_v1/) lowers upper-arm
elevation and replays exactly, but wrist bend and acceleration remain above the old
recording. This does not promote a new full transfer or prove cross-task naturalness.
Other task adapters can use the API; the pinned fork/cup/plate controllers retain
their existing verified behavior. Loaded transport and whole-body locomotion are
outside the shared free-arm module's current scope.

The small improvement harness records bounded candidates, frozen criteria and
promotion evidence. A coding agent diagnoses and proposes changes; there is no
autonomous model training or recursive code-generation service.

The complete H1-03 ordering evaluator is implemented, but a complete cup plus two
plate batches with physical human return is not a verified composed policy. Walking,
moving around the cart, loaded balance and cooperative mobile carrying are absent.
The manipulation adapters keep G1 anchored and the human actors scripted/kinematic.
A separate [floating-base free-reach experiment](floating_reach.md) now verifies
unassisted double-support balance and a reach/return. Pregrasp orientation remains
17.64° off; floating-base grasping, loaded balance and walking are unverified.

Use [controllers.md](controllers.md) for supported commands,
[workflow.md](workflow.md) for authoring, and [data.md](data.md) for exports. Older
research notes and development scripts describe additional experiments; they do not
extend this release's verified scope.
