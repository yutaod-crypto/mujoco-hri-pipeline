# Whole-trajectory pause review

> Research/development notes retained for technical context. Historical selections and study paths below are not the public release inventory. Use [current capabilities](capabilities.md), [controllers](controllers.md) and [data](data.md) for supported examples and commands.

The workflow is **verify a complete trajectory → measure pauses across both actors →
change transition timing → reverify a forecast and fresh execution → select the
new review**. Preserve each baseline and failed attempt. Timing changes can alter
slip and load transfer even when the geometric path is unchanged.

## Selected result

Execution `fork_handover_20261126_124556_563045` completes in **23.78 s**, versus
29.96 s for `fork_handover_20261126_121607_504114`: **6.18 s (20.6%) saved**.
The complete forecast and fresh execution each pass ten physical/object-goal and
ten human-motion checks. All 1,189 controls replay with zero state/time error;
execution matches every forecast phase. Comparison evidence (development reference; not distributed).

## Pickup changes

The previous pickup contained serial timed finger closures, delayed force ramps,
a lift beginning at 7.50 s, and a stationary hold until 13.00 s. Measured low-motion
gaps included 2.74–3.38, 4.38–5.02, 5.54–6.26, 6.44–7.90 and 9.62–13.88 s.

| Transition | Current measured time | Rule |
|---|---:|---|
| Start closure | 2.62 s | Actual palm within 3 mm and below 0.02 m/s; thumb/index closure ramps overlap |
| Start lift | 4.70 s | Thumb ≥0.6 N, index ≥0.8 N, neck-only contact, stable object and settled palm for 0.12 s |
| Start carrying | 6.82 s | Lift finished, actual palm within 3 mm, retained grip and lift above 10 cm for 0.12 s |
| Verify unsupported retention | 6.82–8.82 s | All 100 samples retain the neck with thumb/index, lift above 10 cm and no external support while carrying |

A lost condition resets its timer. The two-second pickup audit still checks every
sample; it now overlaps transport. A negative audit moving its window to 4.70–6.70 s
correctly fails physical pickup. The review excerpt includes this complete evidence
window at original simulation speed.

The shortened pickup changed the later load-transfer transient. A 5 mm robot yield
no longer sustained the required human support. Increasing only that downward arm
yield to 6 mm passed the full transfer. Finger force targets, ordinary contact
physics and support thresholds are unchanged. Failed force-feedback, weight-yield
and slower-ramp probes are archived and excluded from review.

## Remaining measured low-motion intervals

The audit checks the entire recorded trajectory. An interval is listed when every
right-arm joint is below 0.04 rad/s and every right-finger joint is below 0.06 rad/s
for at least 0.25 s. Human motion is measured from all recorded bone transforms
(translation above 0.01 m/s or rotation above 0.08 rad/s). These thresholds include
smooth acceleration/deceleration tails; the intervals are not all idle waits.

| Time, s | Duration, s | Samples with human moving | Recorded phases |
|---|---:|---:|---|
| 0.00–0.88 | 0.88 | 68% | settle, approach |
| 4.24–5.08 | 0.84 | 0% | close, lift |
| 6.82–7.72 | 0.90 | 0% | present_handle |
| 12.38–17.08 | 4.70 | 57% | present_handle, human_grip, human_take_load |
| 17.34–18.04 | 0.70 | 0% | human_take_load, robot_release |
| 19.58–20.40 | 0.82 | 0% | robot_release, human_retention, retreat |

The 0.88 s startup includes the initial 0.5 s simulation settling and smooth approach
acceleration, while the human starts reaching. The 0.84 s interval around lift
includes force verification and smooth lift startup. The 0.90 s carry interval is
the start of a six-second quintic transport, rather than a separate hold command.
The longest robot quiet interval, 4.70 s, spans transport deceleration, the human's
approach and closure, and measured load transfer. Moving the robot through that
interaction would change the grasp task. The final intervals include load evidence,
finger separation and smooth retreat startup. Review them alongside the human
rather than deleting them solely because the robot arm is nearly stationary.

Peak measured robot joint speed is 0.573 rad/s.
Acceleration changes from 1.456 to
1.929 rad/s²; jerk changes from
419.7 to 357.6 rad/s³.
This reduces idle time, not every motion metric. Human motion remains within the
same anatomical and rate limits. The robot's force, support, collision and replay
checks pass; this is one simulator example, not hardware validation.

## Transfer gates retained

- Receiving pose and handle direction must remain ready for 0.25 s.
- Human closure and opposing grip must settle for 0.30 s.
- Measured human support and robot neck grip must persist for 0.30 s before release.
- Robot separation requires 0.20 s evidence.
- Human retention requires 0.60 s; observation can begin during finger opening.
- Retreat observes 1 s retention while moving, then requires the path to finish
  and actual palm error below 3 mm. The independent audit still checks the final
  two seconds of human retention and zero robot contact.

## Reproduce

```bash
PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MUJOCO_GL=egl ./scripts/run.sh scripts/fork_example.py run
./scripts/run.sh scripts/fork_example.py review demonstrations/EXECUTION
```

The pipeline exports `pause_audit.json`, physical/human-motion checks, synchronized
views and the pickup excerpt. The review includes a collapsed whole-trajectory
pause table. Neither rendering nor playback removes frames to hide a pause.

The earlier 31.56→29.96 s refinement only removed duplicate post-release retention
waits; it did not fix the pickup. Its evidence remains in
the earlier comparison (development reference; not distributed). An older
11.50 s pickup trial failed at all three receiving poses and is preserved in
`plans/search_1795712475467600340.json`. These are historical results, not the
currently selected controller. Visual acceptance remains pending.
