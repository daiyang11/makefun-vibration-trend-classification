"""Vibration Trend Classification and Onset Estimation.

Reads one irregularly sampled vibration series (timestamps in elapsed days,
positive amplitudes) from a .in JSON file and writes {"label": ...,
"onset_time": ...} to the matching .out file.

Labels: sustained_rise, step_stable, spike_recovery, no_change,
insufficient_data (rules A / B / C from the brief).

Method (all in log10 amplitude, deterministic, stdlib only):
  1. Split off low "inactive floor" readings: the bottom-most large gap
     (>= 0.60 in log10, i.e. a > 4x drop) between consecutive sorted
     log-values, but only when the lower cluster is a minority of the
     readings (so a brief high spike above a low baseline is not
     mistaken for floor).  A smaller gap is just a second operating level.
  2. Rules A (< 15 active readings) and B (active span < 14 days).
  3. Robust binned trajectory (median log value per time bin).
  4. Find the sharpest sustained departure from the early baseline;
     classify the post-onset shape as rise / step / spike.
  5. Tail-only departure with 2-5 elevated readings and < 7 days from
     its midpoint to the end -> rule C insufficient_data.
  6. Onset is the midpoint between the last at-baseline reading and the
     first sustained elevated reading, using a threshold suited to the
     change type (midpoint of the step for a step/spike, just above the
     baseline for a rise).
"""

import json
import math
import os
import sys

# ---------------------------------------------------------------- tunables
FLOOR_GAP = 0.60        # log10 gap that separates inactive floor readings
MIN_ACTIVE = 15         # rule A
MIN_SPAN_DAYS = 14.0    # rule B
MIN_PRE_N = 6           # confirmed change: readings strictly before onset
MIN_PRE_SPAN = 10.0     # confirmed change: pre-onset span in days
MIN_POST_N = 7          # confirmed change: readings at/after onset
MIN_POST_SPAN = 14.0    # confirmed change: post-onset span in days
DEP_MIN = 0.06          # log10: smallest departure that counts as a change
DEP_MAX = 0.15          # log10: cap on the noise-adaptive departure
TAIL_MAX_READINGS = 5   # rule C: 2..5 elevated tail readings
TAIL_MAX_DAYS = 7.0     # rule C: end minus departure midpoint < 7 days


def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    m = n // 2
    if n % 2:
        return s[m]
    return 0.5 * (s[m - 1] + s[m])


def mad_sigma(xs, center):
    """Robust sigma (in log10) from median absolute deviation."""
    if not xs:
        return 0.03
    dev = median([abs(x - center) for x in xs])
    return 1.4826 * dev


def split_floor(ts, ys):
    """Return indices of active readings.

    The bottom-most gap >= FLOOR_GAP between consecutive sorted log-values
    separates low inactive (floor) readings from active ones -- but only
    when the lower cluster is a minority of the readings.  If the lower
    cluster is the majority it is the baseline itself (e.g. a brief
    high spike above a low baseline), not floor, and nothing is split.
    No such gap means every reading is active.
    """
    n = len(ys)
    order = sorted(range(n), key=lambda i: ys[i])
    srt = [ys[i] for i in order]
    cut = -1
    for j in range(n - 1):
        if srt[j + 1] - srt[j] >= FLOOR_GAP:
            cut = j
            break
    if cut < 0:
        return list(range(n))
    if (cut + 1) * 2 >= n:
        return list(range(n))
    thr = 0.5 * (srt[cut] + srt[cut + 1])
    return [i for i in range(n) if ys[i] > thr]


def bins_of(ts, ys, nbins):
    """Time bins with (center, median log value, count). Empty bins dropped."""
    t0, t1 = ts[0], ts[-1]
    span = t1 - t0
    if span <= 0 or nbins <= 1:
        return [(t0, median(ys), len(ys))]
    width = span / nbins
    out = []
    idx = 0
    n = len(ts)
    for b in range(nbins):
        lo = t0 + width * b
        hi = t0 + width * (b + 1) if b < nbins - 1 else t1 + 1e-9
        vals = []
        while idx < n and ts[idx] < hi:
            if ts[idx] >= lo:
                vals.append(ys[idx])
            idx += 1
        if vals:
            out.append((0.5 * (lo + min(hi, t1)), median(vals), len(vals)))
    return out


def find_onset(ta, ya, thr, start_time=None, stay_late=True):
    """First sustained elevated reading that is a plausible change onset.

    A candidate must (a) sit above thr with the next two readings also
    above it (so a lone glitch does not count), (b) satisfy the
    confirmed-change pre/post counts and spans, and (c) stay elevated
    afterwards -- the median of the readings 4-11 days after the onset
    (rise/step) or within 3 days of it (spike, whose burst is brief)
    must still be above thr, so a brief restart transient that decays
    back to baseline is rejected.  If a candidate fails, the next
    sustained crossing is tried.  Returns the onset time or None.
    """
    m = len(ta)
    for i in range(m):
        if start_time is not None and ta[i] < start_time:
            continue
        if ya[i] <= thr:
            continue
        nxt = ya[i + 1:i + 3]
        if nxt and median(nxt) <= thr:
            continue
        onset = 0.5 * (ta[i - 1] + ta[i]) if i > 0 else ta[0]
        if not confirm(ta, onset):
            continue
        if stay_late:
            w = [y for t, y in zip(ta, ya)
                 if onset + 4.0 <= t <= onset + 11.0]
        else:
            w = [y for t, y in zip(ta, ya)
                 if onset <= t <= onset + 3.0]
        if len(w) >= 2:
            if median(w) <= thr:
                continue
        else:
            nxt3 = ya[i + 1:i + 4]
            if nxt3 and median(nxt3) <= thr:
                continue
        return onset
    return None


def pct(xs, q):
    """q-th percentile of a sorted list (q in [0, 1])."""
    if not xs:
        return 0.0
    s = sorted(xs)
    return s[min(len(s) - 1, max(0, int(q * (len(s) - 1))))]


def confirm(ta, onset):
    """Do the pre/post reading counts and spans support a confirmed change?"""
    pre = [t for t in ta if t < onset]
    post = [t for t in ta if t >= onset]
    if len(pre) < MIN_PRE_N or len(post) < MIN_POST_N:
        return False
    if pre and (onset - pre[0]) < MIN_PRE_SPAN:
        return False
    if post and (ta[-1] - onset) < MIN_POST_SPAN:
        return False
    return True


def rule_c(ta, ya, base, dep):
    """Detect rule C.  Returns the departure midpoint or None.

    The tail departure is the last run of elevated readings (above
    base + dep): count how many of the last readings are elevated, back
    to the last at-baseline reading.  One trailing non-elevated reading
    is tolerated (it may be a glitch); more than that means the
    departure recovered and is not a tail-only departure.
    """
    m = len(ta)
    # last elevated reading, allowing at most one trailing low reading
    j = m - 1
    while j >= 0 and ya[j] <= base + dep:
        j -= 1
    if j < 1 or (m - 1 - j) > 1:
        return None
    k = j
    while k >= 0 and ya[k] > base + dep:
        k -= 1
    tail_n = j - k
    if tail_n < 2 or tail_n > TAIL_MAX_READINGS:
        return None
    run_start = k + 1  # first elevated reading of the tail run
    # the departure must be "only at the very end": no earlier sustained
    # elevation (>= 3 consecutive elevated readings) before the tail.
    run = 0
    for i in range(0, run_start):
        if ya[i] > base + dep:
            run += 1
            if run >= 3:
                return None
        else:
            run = 0
    tail_vals = ya[run_start:j + 1]
    if median(tail_vals) <= base + dep:
        return None
    if tail_vals[-1] <= base + dep * 0.5 and tail_n >= 3:
        return None  # decayed back: a transient, not a departure
    t_first = ta[run_start]
    t_pre = ta[run_start - 1] if run_start > 0 else ta[0]
    mid = 0.5 * (t_pre + t_first)
    if ta[-1] - mid < TAIL_MAX_DAYS:
        return mid
    return None


def classify(ts, vs):
    """Return (label, onset_time or None)."""
    n = len(ts)
    ys = [math.log10(v) if v > 0 else -9.0 for v in vs]

    # ---- 1. floor split -> active readings
    act = split_floor(ts, ys)
    ta = [ts[i] for i in act]
    ya = [ys[i] for i in act]

    # ---- 2. rules A and B (take precedence regardless of shape)
    if len(ta) < MIN_ACTIVE:
        return "insufficient_data", None
    if ta[-1] - ta[0] < MIN_SPAN_DAYS:
        return "insufficient_data", None

    m = len(ta)
    span = ta[-1] - ta[0]

    # ---- 3. baseline from the early raw readings (first 20% of the span,
    # at least 15 days, at least 6 readings) -- covers several cycles
    early_end = ta[0] + max(15.0, 0.20 * span)
    early_vals = [y for t, y in zip(ta, ya) if t <= early_end]
    if len(early_vals) < 6:
        early_vals = ya[:6]
    base = median(early_vals)
    sigma_r = max(0.02, mad_sigma(early_vals, base))

    # ---- 4. robust binned trajectory
    nbins = min(36, max(12, m // 2))
    bins = bins_of(ta, ya, nbins)
    if len(bins) < 3:
        return "no_change", None
    centers = [b[0] for b in bins]
    levels = [b[1] for b in bins]
    nb = len(bins)
    bin_w = span / nbins

    # noise of the bin levels: MAD of residuals from a 3-bin rolling median
    roll = []
    for i in range(nb):
        lo = max(0, i - 1)
        hi = min(nb, i + 2)
        roll.append(median(levels[lo:hi]))
    resid = [levels[i] - roll[i] for i in range(nb)]
    sigma_bin = min(0.08, max(0.015, mad_sigma(resid, 0.0)))
    # SE of a contrast between two 4-bin medians
    se_contrast = 0.886 * sigma_bin
    dep = min(DEP_MAX, max(DEP_MIN, 3.0 * se_contrast))

    late = median(levels[-2:])
    peak = max(levels)

    # ---- 5. sharpest sustained departure: split between bins, pre/post
    # are medians of up to 4 bins on each side; a step's transition fits
    # in one bin (sharpness >= 0.4).  The split must leave at least 10
    # days before it and 14 days after it (the confirmed-change spans),
    # so a fluke in the first few bins cannot pose as a change.
    best = None  # (score, contrast, sharp, k, pre, post)
    for k in range(1, nb):
        if centers[k] - ta[0] < MIN_PRE_SPAN:
            continue
        if ta[-1] - (centers[k] - bin_w) < MIN_POST_SPAN:
            continue
        pre = median(levels[max(0, k - 4):k])
        post = median(levels[k:min(nb, k + 4)])
        contrast = post - pre
        if contrast <= 0:
            continue
        sharp = (levels[k] - levels[k - 1]) / contrast
        score = contrast * (1.0 if sharp >= 0.4 else 0.5)
        if best is None or score > best[0]:
            best = (score, contrast, sharp, k, pre, post)

    if best is not None and best[1] >= dep and best[2] >= 0.4:
        k, pre, post = best[3], best[4], best[5]
        contrast = best[1]
        post_levels = levels[k:]
        if len(post_levels) >= 3:
            third = max(1, len(post_levels) // 3)
            early_post = median(post_levels[:third])
            late_post = median(post_levels[-third:])
        else:
            early_post = post_levels[-1]
            late_post = post_levels[-1]
        post_peak = max(post_levels)
        # local pre level (bins just before the change) for the spike test
        pre_local = median(levels[max(0, k - 3):k])
        # raw peak in the post region (95th pct, glitch-robust)
        post_raw = [y for t, y in zip(ta, ya) if t >= centers[k] - bin_w]
        pre_raw = [y for t, y in zip(ta, ya) if t < centers[k] - bin_w]
        raw_peak = max(post_peak,
                       pct(post_raw, 0.95)) if post_raw else post_peak
        p90_pre = pct(pre_raw, 0.90)
        p90_post = pct(post_raw, 0.90)

        # --- spike: peaked well above the local high operating level,
        # then came back.  The reference is the 90th percentile of the
        # 15 days just before the change (the high operating level), not
        # the mixed median: with recurring operating levels the median
        # sits between the levels and a mere run of high-level readings
        # would look like a spike.  The drop from the peak back to the
        # late level must itself exceed dep (an absolute recovery), so
        # the p95 noise above a flat step plateau does not count.
        local_pre = [y for t, y in zip(ta, ya)
                     if centers[k] - 15.0 <= t < centers[k]]
        p90_local = pct(local_pre, 0.90) if local_pre else p90_pre
        is_spike = False
        if raw_peak - p90_local >= dep and \
                raw_peak - late_post > dep and \
                raw_peak - late_post > 0.4 * (raw_peak - p90_local):
            is_spike = True
        # --- rise: still climbing through the end, and the climb is a
        # substantial share of the whole departure (not a step settling)
        is_rise = (late_post - early_post) > \
            max(dep, 0.35 * (late_post - pre_local))
        # --- step: elevated and flat at the end, and the elevation is
        # sustained to the end (a bimodal low run that later returns to
        # the mix is not a step: its late level falls well short of the
        # immediate post level)
        is_step = (late_post - pre_local) >= dep and \
            (late_post - pre_local) >= 0.7 * (post - pre_local)

        start_t = centers[k] - 2.0 * bin_w
        if is_spike:
            # threshold between the pre-change high operating level and
            # the burst peak (robust to bimodal operating levels).  The
            # high level is taken from the 15 days just before the change
            # so an early restart transient cannot inflate it.
            thr = 0.5 * (p90_local + raw_peak)
            onset = find_onset(ta, ya, thr, start_t, stay_late=False)
            if onset is not None:
                return "spike_recovery", onset
        if is_rise:
            # a rise starts well before its sharpest bin: scan from the
            # start, find_onset skips any early restart transient
            thr = base + max(0.05, 2.0 * sigma_r)
            onset = find_onset(ta, ya, thr, None, stay_late=True)
            if onset is not None:
                return "sustained_rise", onset
        if is_step:
            # midpoint between the local pre-change level and the new
            # plateau (bin medians, robust to a restart transient)
            thr = 0.5 * (pre_local + late_post)
            onset = find_onset(ta, ya, thr, start_t, stay_late=True)
            if onset is not None:
                return "step_stable", onset
        # a change was found but not confirmed / not classified cleanly:
        # fall through to the gradual checks below

    # ---- 6. gradual rise with no sharp step
    if late - base >= max(0.15, 2.0 * dep):
        third = max(1, len(levels) // 3)
        if median(levels[-third:]) - median(levels[:third]) > dep:
            thr = base + max(0.05, 2.0 * sigma_r)
            onset = find_onset(ta, ya, thr, None, stay_late=True)
            if onset is not None:
                return "sustained_rise", onset

    # ---- 7. spike with no sharp step (peak in the middle, ends near base)
    if peak - base >= max(0.15, 2.0 * dep) and late - base < dep:
        pk = levels.index(peak)
        if pk < len(levels) - 1:
            thr = base + 0.5 * (peak - base)
            onset = find_onset(ta, ya, thr, centers[pk] - bin_w,
                               stay_late=False)
            if onset is not None:
                return "spike_recovery", onset

    # ---- 8. rule C: clear upward departure only at the very end
    if rule_c(ta, ya, base, dep) is not None:
        return "insufficient_data", None

    return "no_change", None


def solve_case(data):
    ts = data["timestamps"]
    vs = data["values"]
    if len(ts) != len(vs) or len(ts) < 4:
        return {"label": "insufficient_data", "onset_time": None}
    try:
        label, onset = classify(ts, vs)
    except Exception:
        label, onset = "no_change", None
    if label in ("sustained_rise", "step_stable", "spike_recovery"):
        if onset is None:
            onset = ts[0]
        onset = min(max(onset, ts[0]), ts[-1])
        onset = round(float(onset), 4)
    else:
        onset = None
    return {"label": label, "onset_time": onset}


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    names = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
    for name in names:
        stem = name[:-3]
        with open(os.path.join(in_dir, name), "r", encoding="utf-8") as fh:
            data = json.load(fh)
        ans = solve_case(data)
        with open(os.path.join(out_dir, stem + ".out"), "w",
                  encoding="utf-8") as fh:
            fh.write(json.dumps(ans) + "\n")


if __name__ == "__main__":
    main()
