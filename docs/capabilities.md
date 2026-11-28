# Release scope

The release contains eight selected verified recordings and three supported scripted
manipulation adapters: fork handover, cup collection and bimanual plate clearing.
The nominal examples passed fresh command replay after relocation. Automated
verification and human visual acceptance are distinct; the latter remains pending.

The plate example waits for a measured human-path clearance window, uses the left
hand for pickup, transfers load to the right, and places the plate on the cart.
Its baseline is still wrist-heavy. The proposed shoulder/elbow/torso posture repair
passed a local pickup diagnostic but failed the local receiver closure due to finger
self-contact and insufficient opposing support. It is not shipped as a verified
replacement and is not shown as a successful example.

The checkpoint SDK supports exact deterministic plate continuation and rejects
incompatible model, human configuration or trajectory changes. Its tests verify
state and subsequent command/physics equivalence. The pinned example runner does
not automatically create checkpoints: callers must add saves at phase boundaries
using the SDK. The study-specific checkpoint CLI requires a prepared runtime and
admission ledger; it is not a one-command repair agent.

The small improvement harness records bounded candidates, frozen criteria and
promotion evidence. A coding agent diagnoses and proposes changes; there is no
autonomous model training or recursive code-generation service.

The complete H1-03 ordering evaluator is implemented, but a complete cup plus two
plate batches with physical human return is not a verified composed policy. Walking,
moving around the cart, loaded balance and cooperative mobile carrying are absent.
The G1 is anchored and the human actors are scripted/kinematic.

Use [controllers.md](controllers.md) for supported commands,
[workflow.md](workflow.md) for authoring, and [data.md](data.md) for exports. Older
research notes and development scripts describe additional experiments; they do not
extend this release's verified scope.
