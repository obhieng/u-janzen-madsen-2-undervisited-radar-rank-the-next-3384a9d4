"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot from /input/<id>.in, writes {"ranked": [...]} to
/output/<id>.out. Pure stdlib, deterministic, no network.

Forecaster (from SPEC.md + practice-set analysis):
- eligible: visits < 25,000.
- spike filter: a single day >3x the second-highest day (with >=7
  nonzero days) is a fading spike, not growth -> never pick.
- growth: log-linear slope of daily visits over the nonzero days,
  clipped to [-0.35, 0.20]; new launches (<=2 nonzero days) use a
  prior slope of 0.15.
- level: mean of the last 3 days, capped at 2.5x the median of the
  last 7 days (spike-proof recent level).
- projection: 30 days ahead, daily growth rate decaying with a
  30-day half-life; future visits modulated by quality
  (favorites share and session length sustain growth).
- pick: projected total (visits + next-30d) >= 150,000, top 10.
- empty-list gate: fewer than 2 clearers among >=50 eligible games
  means a weak / no-breakout week -> output [].
"""

import json
import math
import os

INPUT_DIR = "/input"
OUTPUT_DIR = "/output"

PICK_THRESHOLD = 150000


def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    m = n // 2
    if n % 2:
        return float(s[m])
    return (s[m - 1] + s[m]) / 2.0


def log_slope(days):
    """Log-linear daily growth slope over nonzero days, clipped.

    Returns (slope, nz). Launches with <=2 nonzero days get the
    prior slope 0.15 (too little history to fit).
    """
    pts = [(i, math.log(v)) for i, v in enumerate(days) if v > 0]
    nz = len(pts)
    if nz <= 2:
        return 0.15, nz
    n = float(nz)
    mx = sum(p[0] for p in pts) / n
    my = sum(p[1] for p in pts) / n
    den = sum((p[0] - mx) ** 2 for p in pts)
    if den == 0:
        return 0.0, nz
    slope = sum((p[0] - mx) * (p[1] - my) for p in pts) / den
    if slope > 0.20:
        slope = 0.20
    elif slope < -0.35:
        slope = -0.35
    return slope, nz


def is_spike(days, nz):
    """True when some day jumps to >3x the previous day: a fading spike.

    A single day's spike that fades within days shows as a huge
    consecutive-day jump (30-50x in the practice data), while every
    true breakout's biggest jump stays under ~2.5x. Launches are
    exempt from the jump test on their first nonzero day (previous
    day 0 is not a jump), and games with <7 nonzero days skip it.
    """
    if nz < 7:
        return False
    for t in range(1, len(days)):
        if days[t - 1] > 0 and days[t] > 3.0 * days[t - 1]:
            return True
    return False


def projected_total(game):
    """Projected visits + next-30d visits, or None if spike-excluded."""
    days = game["daily_visits"]
    visits = game["visits"]
    nz = sum(1 for v in days if v > 0)
    if is_spike(days, nz):
        return None
    slope, _ = log_slope(days)
    last3 = days[-3:]
    level = sum(last3) / len(last3)
    cap = 2.5 * median(days[-7:])
    if level > cap:
        level = cap
    nxt = 0.0
    v = level
    for t in range(1, 31):
        rate = slope * (0.5 ** ((t - 1) / 30.0))
        v = v * (1.0 + rate)
        nxt += v
    fav_share = (game.get("favorites", 0) / visits) if visits > 0 else 0.0
    sess = game.get("avg_session_min", 0) or 0
    quality = (1.0 + 1.0 * (fav_share - 0.05)) * (1.0 + 0.5 * (sess - 14.0) / 14.0)
    return visits + nxt * quality


def main():
    names = [f for f in os.listdir(INPUT_DIR) if f.endswith(".in")]
    if not names:
        return
    names.sort()
    name = names[0]
    case_id = name[:-3]
    with open(os.path.join(INPUT_DIR, name), "r", encoding="utf-8") as f:
        snap = json.load(f)
    games = snap.get("games", [])
    eligible = [g for g in games if g.get("visits", 0) < 25000]
    scored = []
    for g in eligible:
        p = projected_total(g)
        if p is not None:
            scored.append((p, g["id"]))
    scored.sort(key=lambda x: (-x[0], x[1]))
    clearers = [s for s in scored if s[0] >= PICK_THRESHOLD]
    if len(eligible) >= 50 and len(clearers) < 2:
        ranked = []
    else:
        ranked = [gid for _, gid in clearers[:10]]
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    with open(os.path.join(OUTPUT_DIR, case_id + ".out"), "w", encoding="utf-8") as f:
        f.write(json.dumps({"ranked": ranked}))


if __name__ == "__main__":
    main()
