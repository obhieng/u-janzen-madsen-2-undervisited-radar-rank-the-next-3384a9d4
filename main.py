#!/usr/bin/env python3
"""Undervisited Radar: rank the Roblox games most likely to pass 100k visits.

Reads one snapshot from /input/<id>.in, writes {"ranked": [...]} to
/output/<id>.out. Python 3.13, standard library only, no network,
deterministic (same input bytes -> same output bytes).

Method (fitted on the 12 public practice snapshots; see README in the
repository history for the numbers):
  * Only games with visits < 25,000 are eligible.
  * Spike filter: a game whose daily visits jump >3x over the median of
    the previous 3 days (with >=7 nonzero days) is a one-day spike that
    fades; it is excluded outright.
  * Growth: log-linear slope of daily visits over the full 14 days
    (nonzero days only), clipped to [-0.35, 0.20]. Games with <=2 nonzero
    days get a prior slope of 0.15 (fresh launches).
  * Level: mean of the last 3 days, each capped at 2.5x the median of
    the last 7 days (spike-trimmed).
  * Projection: next-30-days visits by growing the level at the fitted
    slope, with the growth rate halving every 30 days. A quality
    multiplier rewards high favorites share and long sessions, the two
    staying-power signals in the data.
  * Pick games whose projected total (visits + projected next 30 days)
    reaches 150,000, ranked by projected total, at most 10.
  * Empty-list gate: on a full snapshot (>=50 eligible games), if fewer
    than 2 games clear the bar, output [] -- a week where nothing
    breaks out scores 1 only on an empty list, and a lone marginal
    pick is far more likely to be a fizzle than a breakout.
"""

import json
import math
import os

INPUT_DIR = "/input"
OUTPUT_DIR = "/output"

ELIGIBLE_VISITS = 25000
THRESHOLD = 150000
MAX_PICKS = 10
SLOPE_MIN = -0.35
SLOPE_MAX = 0.20
PRIOR_SLOPE = 0.15
HALF_LIFE_DAYS = 30
PROJECTION_DAYS = 30
JUMP_LIMIT = 3.0
MIN_NONZERO_FOR_JUMP = 7
MIN_ELIGIBLE_FOR_GATE = 50
MIN_CLEARERS = 2


def median(values):
    ordered = sorted(values)
    return ordered[len(ordered) // 2]


def log_slope(daily):
    """Log-linear slope of daily visits over the whole series (nonzero days)."""
    xs = []
    ys = []
    for i, v in enumerate(daily):
        if v > 0:
            xs.append(i)
            ys.append(math.log(v))
    if len(xs) < 2:
        return None
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    den = sum((x - mx) ** 2 for x in xs)
    if den == 0:
        return 0.0
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den


def jump_ratio(daily):
    """Largest single-day jump vs the median of the previous 3 days."""
    worst = 0.0
    for t in range(1, len(daily)):
        base = median(daily[max(0, t - 3):t])
        if base > 0:
            ratio = daily[t] / base
            if ratio > worst:
                worst = ratio
    return worst


def project_next30(level, slope):
    """Sum of daily visits over the next 30 days.

    Daily visits grow at `slope` (log/day), with the growth rate
    halving every HALF_LIFE_DAYS days.
    """
    total = 0.0
    c = slope * HALF_LIFE_DAYS / math.log(2)
    for t in range(1, PROJECTION_DAYS + 1):
        total += level * math.exp(c * (1 - 0.5 ** (t / HALF_LIFE_DAYS)))
    return total


def score_game(game):
    """Projected total visits 30 days out, or None if the game is excluded."""
    visits = game["visits"]
    if visits >= ELIGIBLE_VISITS:
        return None
    daily = game["daily_visits"]
    if not daily:
        return None
    nonzero = sum(1 for v in daily if v > 0)
    if nonzero == 0:
        return None
    if jump_ratio(daily) > JUMP_LIMIT and nonzero >= MIN_NONZERO_FOR_JUMP:
        return None
    slope = log_slope(daily)
    if slope is None or nonzero <= 2:
        slope = PRIOR_SLOPE
    slope = max(SLOPE_MIN, min(SLOPE_MAX, slope))
    recent = daily[-7:] if len(daily) >= 7 else daily
    cap = 2.5 * max(median(recent), 1)
    last3 = daily[-3:]
    level = sum(min(v, cap) for v in last3) / len(last3)
    if level <= 0:
        return None
    fav_share = game["favorites"] / visits if visits > 0 else 0.0
    session = game["avg_session_min"]
    quality = (1.0 + 1.0 * (fav_share - 0.05)) * (1.0 + 0.5 * (session - 14.0) / 14.0)
    return visits + project_next30(level, slope) * quality


def rank(snapshot):
    games = snapshot.get("games", [])
    scored = []
    eligible_count = 0
    for game in games:
        if game["visits"] < ELIGIBLE_VISITS:
            eligible_count += 1
        total = score_game(game)
        if total is not None and total >= THRESHOLD:
            scored.append((total, game["id"]))
    # Highest projected total first; id breaks ties deterministically.
    scored.sort(key=lambda item: (-item[0], item[1]))
    if eligible_count >= MIN_ELIGIBLE_FOR_GATE and len(scored) < MIN_CLEARERS:
        return []
    return [gid for _, gid in scored[:MAX_PICKS]]


def main():
    names = sorted(n for n in os.listdir(INPUT_DIR) if n.endswith(".in"))
    if not names:
        return
    in_name = names[0]
    case_id = in_name[:-3]
    with open(os.path.join(INPUT_DIR, in_name), "r", encoding="utf-8") as fh:
        snapshot = json.load(fh)
    ranked = rank(snapshot)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    with open(os.path.join(OUTPUT_DIR, case_id + ".out"), "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"ranked": ranked}) + "\n")


if __name__ == "__main__":
    main()
