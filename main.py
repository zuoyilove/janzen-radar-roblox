#!/usr/bin/env python3
"""Rank the games most likely to break out next, from one snapshot.

Usage: the grader calls this with two file paths (input snapshot, output
answer). With no arguments it reads the first *.in file under /input and
writes the matching *.out file under /output, which is how the local
checks run it. Only the standard library is used, the output is fully
determined by the input, and nothing is fetched from anywhere.

What it does, in plain terms: for every game with fewer than 25,000
visits, it scores how breakout-shaped the game looks, using two small
regressions fitted beforehand on the twelve public practice snapshots
(their 30-day outcomes are published, so the fit is on real outcomes).
One regression estimates the chance the game breaks out; the other
forecasts how many extra visits it will gather. The two orderings are
blended evenly, and the games whose breakout chance clears 0.2 are
returned, best first, at most ten. A separate week-level check looks at
whether the whole platform's daily visits are drifting up: on a week
where they sag, nothing breaks out, so the answer is an empty list.

Every fitted number below is a constant from that earlier fit. The
features are built to shrug off one-day spikes: daily counts are capped
at four times the game's own nonzero median before any slope is taken.
"""

import json
import math
import os
import statistics
import sys

# Breakout-chance regression. The first number is the intercept; the
# rest line up with the 22 features game_features returns, in order:
#   log last-day visits, log current level, slope, slope x favorites,
#   slope x session, favorites share, session, log age, age >= 90,
#   log visits, nonzero share, fresh launch, launch level gap,
#   launch x favorites, launch x session, flat game, flat quality,
#   level excess, spike size, 7-day slope, favorites x session,
#   single-day game.
LOGIT_W = [-6.172713, 1.206464, 0.701563, 0.951919,
           -0.008972, 0.246225, 0.723845, 0.416996,
           0.06943, -0.771766, -0.041041, 0.159987,
           -0.054654, 0.277776, -0.029877, 0.339293,
           0.440446, 0.15773, 0.991546, -1.066997,
           -0.532228, -0.54463, 0.301234]
LOGIT_MU = [4.727516, 4.668905, 0.011067, 0.000629,
            0.008546, 0.052467, 0.694935, 3.572775,
            0.322151, 8.060291, 0.852258, 0.127312,
            -0.156437, 0.006615, 0.085019, 0.353978,
            0.015113, 0.184622, 0.67794, 0.011036,
            0.043391, 0.022366]
LOGIT_SD = [1.571009, 1.495997, 0.080302, 0.004807,
            0.061682, 0.029847, 0.387407, 1.581743,
            0.4673, 1.31499, 0.287697, 0.333322,
            0.514737, 0.020598, 0.261414, 0.478203,
            0.031958, 0.35542, 0.802604, 0.108251,
            0.042145, 0.147869]

# Extra-visits regression. The first number is the intercept; the rest
# line up with the 10 features game_features returns, in order:
#   slope, slope x favorites, favorites share, session, log age,
#   age >= 90, log visits, nonzero share, level excess, log acceleration.
# The prediction is exp(z + log(30 * current level)) - 1.
RIDGE_W = [-0.029824, 0.422743, 0.155447, 0.059773,
           0.053768, 0.083861, -0.15213, -0.110962,
           0.02597, -0.270763, -0.081266]
RIDGE_MU = [0.011067, 0.000629, 0.052467, 0.694935,
            3.572775, 0.322151, 8.060291, 0.852258,
            0.184622, 0.444218]
RIDGE_SD = [0.080302, 0.004807, 0.029847, 0.387407,
            1.581743, 0.4673, 1.31499, 0.287697,
            0.35542, 1.245575]

PROB_MIN = 0.2
DRIFT_MIN = 1.075
MAX_RANKED = 10
MAX_VISITS = 25000


def clamp(v, low, high):
    if v < low:
        return low
    if v > high:
        return high
    return v


def loglin_slope(positions, values):
    """Slope of log(values) against positions, by least squares.

    Needs at least three points; anything less, or a flat x-range,
    gives a slope of zero rather than an error.
    """
    if len(positions) < 3:
        return 0.0
    xs = positions
    ys = [math.log(values[i]) for i in positions]
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    var = sum((x - mx) ** 2 for x in xs)
    if var == 0:
        return 0.0
    cov = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    return cov / var


def game_features(game):
    """Build the two feature vectors for one game, plus a level offset.

    Daily counts are winsorised at four times the game's nonzero median
    so a single spike day cannot dominate the slope. The current level
    is the median of the last three nonzero days.
    """
    d = game["daily_visits"]
    n = len(d)
    nz_vals = [v for v in d if v > 0]
    nz_idx = [i for i, v in enumerate(d) if v > 0]
    base = statistics.median(nz_vals) if nz_vals else 0.0
    cap = 4.0 * max(1.0, base)
    dw = [min(v, cap) for v in d]
    recent = [dw[i] for i in nz_idx[-3:]] if nz_idx else [0.0]
    level = statistics.median(recent)
    slope = clamp(loglin_slope(nz_idx, dw), -0.3, 0.4)
    late_idx = [i for i in nz_idx if i >= n - 7]
    slope7 = clamp(loglin_slope(late_idx, dw), -0.3, 0.4)
    fav = game["favorites"] / max(1, game["visits"])
    sess = game["avg_session_min"] / 20.0
    age = game["days_since_release"]
    old = 1.0 if age >= 90 else 0.0
    launch = 1.0 if len(nz_vals) <= 4 else 0.0
    log_last = math.log1p(d[-1]) if d else 0.0
    log_level = math.log1p(level)
    flat = 1.0 if (len(nz_vals) == 14 and abs(slope) < 0.03) else 0.0
    excess = math.log1p(max(0.0, (level - base) / max(1.0, base)))
    if d:
        spike = math.log(max(1.0, min(60.0, max(d) / max(1.0, base))))
    else:
        spike = 0.0
    prev = statistics.median(d[-10:-3]) if n >= 10 else base
    last3 = statistics.median(d[-3:]) if d else 0.0
    log_accel = math.log(clamp(last3 / max(1.0, prev), 0.05, 20.0))
    nz_share = len(nz_vals) / 14.0
    log_vis = math.log1p(game["visits"])
    log_age = math.log(age)
    launch_gap = -abs(log_last - math.log(1000.0)) * launch
    single = 1.0 if len(nz_vals) == 1 else 0.0
    logit = [log_last, log_level, slope, slope * fav, slope * sess,
             fav, sess, log_age, old, log_vis, nz_share, launch,
             launch_gap, fav * launch, sess * launch, flat,
             flat * fav * sess, excess, spike, slope7, fav * sess,
             single]
    ridge = [slope, slope * fav, fav, sess, log_age, old, log_vis,
             nz_share, excess, log_accel]
    offset = math.log(30.0 * max(1.0, level))
    return logit, ridge, offset


def dot(weights, means, sds, xs):
    """Standardised linear combination: intercept plus weighted z-scores."""
    total = weights[0]
    for w, mu, sd, x in zip(weights[1:], means, sds, xs):
        total += w * (x - mu) / sd
    return total


def sigmoid(z):
    z = clamp(z, -30.0, 30.0)
    return 1.0 / (1.0 + math.exp(-z))


def platform_drift(games):
    """Whole-platform drift: second-half daily visits over first-half.

    Each game's series is split in half, so on a 14-day snapshot this
    compares the last 7 days with the first 7, and on a shorter series
    (the brief's 7-day example) it still compares two different halves
    instead of a window with itself.
    """
    first = 0
    last = 0
    for g in games:
        d = g["daily_visits"]
        k = max(1, len(d) // 2)
        first += sum(d[:k])
        last += sum(d[-k:])
    return last / max(1, first)


def rank(games):
    """Return the ranked list of eligible game ids for one snapshot."""
    if platform_drift(games) < DRIFT_MIN:
        return []

    scored = []
    for g in games:
        if g["visits"] >= MAX_VISITS:
            continue
        logit, ridge, offset = game_features(g)
        p = sigmoid(dot(LOGIT_W, LOGIT_MU, LOGIT_SD, logit))
        z = dot(RIDGE_W, RIDGE_MU, RIDGE_SD, ridge)
        extra = math.exp(clamp(z + offset, 0.0, 20.0)) - 1.0
        scored.append((g["id"], p, extra))

    by_prob = sorted(scored, key=lambda t: (-t[1], t[0]))
    by_extra = sorted(scored, key=lambda t: (-t[2], t[0]))
    pos_prob = {gid: k for k, (gid, _, _) in enumerate(by_prob)}
    pos_extra = {gid: k for k, (gid, _, _) in enumerate(by_extra)}
    blended = sorted(
        scored,
        key=lambda t: (0.5 * pos_prob[t[0]] + 0.5 * pos_extra[t[0]], t[0]),
    )
    return [gid for gid, p, _ in blended if p >= PROB_MIN][:MAX_RANKED]


def main(argv):
    if len(argv) >= 3:
        in_path, out_path = argv[1], argv[2]
    else:
        in_dir = "/input"
        names = sorted(f for f in os.listdir(in_dir) if f.endswith(".in"))
        in_path = os.path.join(in_dir, names[0])
        case_id = names[0][:-3]
        out_path = os.path.join("/output", case_id + ".out")
        os.makedirs("/output", exist_ok=True)
    with open(in_path, "r", encoding="utf-8") as fh:
        snap = json.load(fh)
    ranked = rank(snap["games"])
    answer = {"ranked": ranked}
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(answer, fh)
        fh.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
