# Floating one-plate controller v1

Versioned reset/reference and the exact source snapshot used by the admitted full
execution. Use `scripts/prepare_floating_plate.py`, `scripts/run_floating_plate.py` and the commands in
[the guide](../../docs/floating_plate.md). The default `run_example.py plate` stays
on the earlier anchored controller.

Scope: one observed-wait, left pickup, **bimanual** cart placement, release and
lowered-arm finish. No right-only takeover, walking, full multi-batch H1-03 or
cross-reset success claim. Human visual review is pending.
