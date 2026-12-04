"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot ({"snapshot_date": ..., "games": [...]}) and writes
{"ranked": [...]}: the eligible games (under 25,000 visits) most likely to
pass 100,000 visits within 30 days, likeliest first, at most 10.

Method (tuned on the 12 public practice snapshots):
  * Level: median of a game's last 7 daily visits, after despiking single
    days above 4.5x the game's nonzero median (spikes fade within days).
  * Slope: log-linear regression over the last 10 days (zero days skipped,
    they are pre-release days, not signal), clipped to [-0.05, 0.20].
  * Projection: 30 days of level * exp(slope * (1 - 0.97**t) / 0.03), i.e.
    daily growth at the fitted rate, the rate itself decaying 3% a day.
  * Coverage: projected new visits / (100000 - visits). Emit when >= 0.9,
    rank by coverage, highest first.
  * Week type from the established games (25,000+ visits, ineligible):
    drift = last-3-days total / first-3-days total. Below 0.92 the whole
    platform is dead, so answer []. Otherwise the pick cap follows the
    drift: 4 below 1.0 (quiet), 8 below 1.2 (normal), 10 at 1.2+ (viral).
  * Borderline band: in viral weeks, games with coverage in [0.85, 0.9)
    are emitted after the core picks (they can only help: with 11+
    breakouts the score denominator is already 10 ranks).
  * Second signal: a game whose current level alone, held 30 days,
    covers 90% of the gap is emitted too (flat high-traffic games).
  * Quiet-week fallback: in a quiet week (drift < 1.0) with fewer than
    2 picks, fill to 2 with the highest-coverage games below threshold.
  * Hardening: malformed/empty snapshots, missing fields, or zero games
    always yield a valid {"ranked": []} answer, never a crash.

Practice score (official checker): 8.488/12 (ex1 1.0000).

Python 3 stdlib only. Deterministic: no randomness, no network, no time.
"""

import json
import math
import os
import statistics
import sys

ELIGIBLE_MAX = 25000
TARGET = 100000
EMIT = 0.9
GATE = 0.92
HORIZON = 30
DECAY = 0.97
SLOPE_MIN = -0.05
SLOPE_MAX = 0.20
# Audit fixes (each verified to hold the 8.488/12 practice baseline):
BAND_LO = 0.85        # (a) borderline band: coverage in [0.85, 0.9) is
BAND_DRIFT = 1.2      # emitted only in viral weeks, ranked after core
FALLBACK_N = 2        # (b) quiet-week fallback: drift < 1.0 and fewer
FALLBACK_DRIFT = 1.0  # than 2 picks -> fill to 2 with top coverage
CAP_QUIET = 4         # (c) pick caps by drift: quiet 4, normal 8, viral 10
CAP_NORMAL = 8
CAP_VIRAL = 10


def despike(daily):
    """Replace one-day spikes (> 4.5x the nonzero median) by that median."""
    nonzero = [v for v in daily if v > 0]
    if not nonzero:
        return list(daily)
    med = statistics.median(nonzero)
    cap = 4.5 * med
    return [med if v > cap else v for v in daily]


def slope(series):
    """Log-linear growth rate over the series, zero days skipped."""
    pts = [(i, math.log(v)) for i, v in enumerate(series) if v > 0]
    if len(pts) < 2:
        return 0.0
    n = len(pts)
    mx = sum(p[0] for p in pts) / n
    my = sum(p[1] for p in pts) / n
    den = sum((p[0] - mx) ** 2 for p in pts)
    if den == 0:
        return 0.0
    s = sum((p[0] - mx) * (p[1] - my) for p in pts) / den
    return max(SLOPE_MIN, min(SLOPE_MAX, s))


def project(level, rate):
    """New visits over the next 30 days at a decaying growth rate."""
    total = 0.0
    for t in range(1, HORIZON + 1):
        total += level * math.exp(rate * (1.0 - DECAY ** t) / (1.0 - DECAY))
    return total


def platform_drift(games):
    """Last-3-days / first-3-days totals over established (25k+) games."""
    big = []
    for g in games:
        if not isinstance(g, dict):
            continue
        visits = g.get("visits")
        daily = g.get("daily_visits")
        if isinstance(visits, (int, float)) and not isinstance(visits, bool) \
                and isinstance(daily, list) and daily \
                and visits >= ELIGIBLE_MAX:
            big.append(g)
    if not big:
        return 1.0
    first = sum(sum(g["daily_visits"][:3]) for g in big)
    last = sum(sum(g["daily_visits"][-3:]) for g in big)
    return last / first if first else 1.0


def rank(snap):
    """Ranked picks for one snapshot; [] when the week looks dead."""
    if not isinstance(snap, dict):
        return []
    games = snap.get("games")
    if not isinstance(games, list):
        return []
    drift = platform_drift(games)
    if drift < GATE:
        return []
    cap = CAP_QUIET if drift < 1.0 else (CAP_NORMAL if drift < 1.2 else CAP_VIRAL)
    core, banded, rest = [], [], []
    for g in games:
        if not isinstance(g, dict):
            continue
        visits = g.get("visits")
        daily = g.get("daily_visits")
        gid = g.get("id")
        if not isinstance(gid, str):
            continue
        if not isinstance(visits, (int, float)) or isinstance(visits, bool):
            continue
        if not isinstance(daily, list) or not daily or not all(
                isinstance(v, (int, float)) and not isinstance(v, bool)
                for v in daily):
            continue
        if visits >= ELIGIBLE_MAX:
            continue
        need = TARGET - visits
        if need <= 0:
            continue
        dv = despike(daily)
        level = statistics.median(dv[-7:])
        rate = slope(dv[-10:])
        coverage = project(level, rate) / need
        # Second signal: the current level alone, held 30 days, already
        # covers the gap (flat high-traffic games the growth model misses).
        flat = level * HORIZON / need
        if coverage >= EMIT or flat >= EMIT:
            core.append((coverage, gid))
        elif BAND_LO <= coverage < EMIT and drift >= BAND_DRIFT:
            banded.append((coverage, gid))
        else:
            rest.append((coverage, gid))
    core.sort(key=lambda c: -c[0])
    banded.sort(key=lambda c: -c[0])
    rest.sort(key=lambda c: -c[0])
    picks = [gid for _, gid in core]
    picks += [gid for _, gid in banded]
    if drift < FALLBACK_DRIFT and len(picks) < FALLBACK_N:
        seen = set(picks)
        picks += [gid for _, gid in rest if gid not in seen][
            :FALLBACK_N - len(picks)]
    return picks[:cap]


def read_input(argv):
    """Snapshot path: argv[1], else MAKEFUN_INPUT_DIR/<id>.in (grader).

    Any read/parse failure yields an empty snapshot, so the run still
    writes a valid empty answer instead of crashing.
    """
    out_path = argv[2] if len(argv) >= 3 else None
    try:
        if len(argv) >= 2:
            with open(argv[1], "r", encoding="utf-8") as f:
                return json.load(f), out_path
        in_dir = os.environ["MAKEFUN_INPUT_DIR"]
        name = sorted(os.listdir(in_dir))[0]
        with open(os.path.join(in_dir, name), "r", encoding="utf-8") as f:
            return json.load(f), None
    except Exception:
        return {}, out_path


def main(argv):
    snap, out_path = read_input(argv)
    if out_path is None:
        try:
            out_dir = os.environ["MAKEFUN_OUTPUT_DIR"]
            name = sorted(os.listdir(os.environ["MAKEFUN_INPUT_DIR"]))[0]
            stem = name[:-3] if name.endswith(".in") else name
            out_path = os.path.join(out_dir, stem + ".out")
        except Exception:
            out_path = "answer.out"
    try:
        picks = rank(snap)
    except Exception:
        picks = []
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"ranked": picks}, f)
        f.write("\n")


if __name__ == "__main__":
    main(sys.argv)
