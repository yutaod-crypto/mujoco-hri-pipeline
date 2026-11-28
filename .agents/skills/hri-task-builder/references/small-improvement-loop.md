# Bounded action improvement

Use `scripts/hri_improve.py` for the cup/plate component harness; see
`docs/controllers.md` from the repository root. A coding agent proposes changes;
the harness records candidate execution, fixed criteria, budgets and evidence.

Start with one component and a small explicit trial budget (two is a useful default,
not permission to extend an exhausted study). Reuse verified evidence for unchanged
parts. Change one meaningful cause at a time, keep failures, and stop at the stated
budget. Do not lower force/collision/support predicates to admit a candidate.

For deterministic plate repairs use `docs/checkpoint_repairs.md`: reconstruct a
verified prefix once when necessary, then restore full state before the faulty
segment. Local continuation must retain its diagnostic scope. Admit only a full
from-reset run with independent audits and fresh command replay. The current
posture repair is not a verified replacement for the pinned plate controller.
