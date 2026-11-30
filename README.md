# Vibration Trend Classification and Onset Estimation

Entry for the make.fun bounty
[Vibration Trend Classification and Onset Estimation](https://make.fun/bounty/u-quick-pika-95-7579-vibration-trend-classification-8b5c2a08)
($20, winner-take-all).

## What it does

`main.py` reads one irregularly sampled vibration series and reports what
happened to its baseline and when.

Input: one UTF-8 JSON line per case, `{"timestamps": [...], "values": [...]}`
— timestamps are elapsed days in `[0, 3650]`, strictly increasing; values
are positive amplitudes (at most 1,000,000). One `.in` file per case in the
input directory.

Output: one UTF-8 JSON line per case, `{"label": ..., "onset_time": ...}`,
written to the matching `.out` file in `MAKEFUN_OUTPUT_DIR`
(default `/output`). For a change, `onset_time` is a finite number inside
the input time range; otherwise it is `null`.

Labels:

| label | meaning |
|---|---|
| `sustained_rise` | baseline keeps rising through the end of the series |
| `step_stable` | baseline moves to a persistent higher plateau |
| `spike_recovery` | a genuine multi-reading, multi-day elevation, then a recovery toward the earlier baseline |
| `no_change` | baseline essentially unchanged (including negligible drift and temporary effects alone) |
| `insufficient_data` | too few active readings (rule A), active span under 14 days (rule B), or a clear upward departure only at the very end with 2–5 elevated readings and under 7 days from its midpoint to the end (rule C) |

## How it works

All analysis is done in log10 amplitude, with the Python standard library
only — no network, no dependencies, deterministic (two runs produce
byte-identical output).

1. **Inactive floor split.** The bottom-most large gap (≥ 0.60 in log10)
   between consecutive sorted log-values separates low inactive (floor)
   readings from active ones — but only when the lower cluster is a
   minority of the readings, so a brief high spike above a low baseline
   is not mistaken for floor. A smaller gap is just a second operating
   level, not floor.
2. **Rules A and B** (fewer than 15 active readings, or active span under
   14 days) take precedence regardless of shape.
3. **Robust binned trajectory.** Median log value per time bin; the
   departure threshold adapts to the bin-level noise (a contrast between
   two 4-bin medians must exceed 3 standard errors and a 0.06 log floor).
4. **Change-point detection.** The sharpest sustained departure from the
   early baseline (transition inside one bin), with pre/post spans that
   meet the confirmed-change requirements (≥ 6 readings spanning ≥ 10
   days before, ≥ 7 spanning ≥ 14 days after). The post-onset shape
   decides the label: a peak that recovers most of the way is a spike, a
   post-onset level that keeps climbing is a rise, an elevated flat
   plateau is a step.
5. **Onset refinement.** The onset is the midpoint between the last
   at-baseline reading and the first sustained elevated reading, using a
   threshold suited to the change type (midpoint of the step for a step,
   just above the baseline for a rise, between the pre-change high
   operating level and the burst peak for a spike). A candidate onset
   must stay elevated afterwards, so a brief restart transient that
   decays back to baseline is rejected; if a candidate fails, the next
   sustained crossing is tried.
6. **Rule C** (tail-only departure) is checked explicitly, tolerating one
   trailing low reading (a possible glitch).

Temporary effects are handled throughout: uneven sampling and multi-day
gaps, inactive periods (floor readings or no readings), restart
transients, recurring operating levels (the spike reference uses the
local high operating level, not the mixed median), isolated sensor
glitches (a lone high reading never counts as a departure), and
daily/weekly cycles plus heavy-tailed noise (medians and MAD throughout).

## Running it

```sh
python3 -P -s main.py
```

It processes every `*.in` file in `MAKEFUN_INPUT_DIR` (default `/input`)
and writes the matching `*.out` file to `MAKEFUN_OUTPUT_DIR`
(default `/output`).

## Tests

Verified locally against the kit's 8 public dev examples with the kit's
own checker (`node examples/reference/checker/main.ts`): **8/8 pass**
(three onsets reproduce the reference exactly). Also stress-tested on
34 synthetic cases mimicking the brief's generator (gaps, floor
readings, restart transients, recurring operating levels, glitches,
ramps, two-stage and slowing rises, rules A/B/C): 30/34 pass on label
and onset; the remaining misses are slow smooth rises whose onset lands
0.3–1.5 days past the ±4-day tolerance and one heavily bimodal small
step. A 30,000-reading case runs in ~0.3 s (per-case cap 1.2 s), and
two runs are byte-identical.

## License

MIT — see `LICENSE`.
