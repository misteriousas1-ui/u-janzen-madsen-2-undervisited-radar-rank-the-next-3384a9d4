"""Undervisited Radar: spike-robust breakout forecaster.

Reads one Roblox snapshot (MAKEFUN_INPUT_DIR/<id>.in) and writes a ranked
shortlist of at most 10 eligible game ids to MAKEFUN_OUTPUT_DIR/<id>.out as
{"ranked": [...]}. Python 3.13, standard library only, fully deterministic.

Idea, in one line: a breakout is a game whose *sustained* daily level is
already high, whose daily visits keep climbing on a log scale, and whose
players actually stay (favorites + session length) -- not a game carried by
one loud day.

Method:
  * Spike-robust level. A day only counts as a spike when it towers over its
    OWN neighbours (3x the pre-spike baseline). A spiked day is replaced by
    that baseline, so a one-day viral blip cannot fake a high level. The
    level is a recency-weighted mean of the last three cleaned days.
  * Shrunk log-linear slope. Ordinary least squares of log(daily + 1) on the
    day index, shrunk toward zero with a Bayesian prior (prior sd 0.10,
    noise 0.35), so short or noisy histories do not get wild slopes. Only
    days after the game's release are used; a game with too little history
    gets slope 0 rather than a guess.
  * Staying power. Favorites share and session length, each z-scored against
    the platform's typical game (favorites/visits mean 0.0525, sd 0.0298;
    session mean 13.88 min, sd 7.68), averaged and clamped. A game people
    favorite and sit in keeps growing; a game they bounce off does not.
  * Score = ln(level) + 8 * slope + 0.35 * quality - ln(100000 - visits).
    The last term is the distance still to cover: a game 5,000 visits from
    the line needs far less daily fire than one 90,000 away.
  * Picks are every eligible game scoring at least -4.0, best first, at most
    10. A game that cannot plausibly close the gap is never listed, because
    extra wrong picks cost points.
  * No-breakout rule. When the whole platform is drifting down (the
    established games' last day under 0.88x their first day) and no candidate
    scores at least 2.5, the honest answer is the empty list: a week where
    nothing breaks out is passed only by picking nothing.
"""

import json
import math
import os

TARGET = 100000          # visits a breakout must reach within 30 days
ELIGIBLE_MAX = 25000     # only games below this many visits may be picked
MAX_PICKS = 10

FAV_MU, FAV_SD = 0.0525, 0.0298
SESS_MU, SESS_SD = 13.88, 7.68
PRIOR_SD, NOISE = 0.10, 0.35
SLOPE_W = 8.0            # weight of the shrunk log-slope in the score
QUALITY_W = 0.35         # weight of staying power in the score
PICK_MIN = -4.0          # minimum score to list a game at all
STRONG_MIN = 2.5         # a candidate this strong overrules a weak week
DRIFT_MIN = 0.88         # platform drift below this means a weak week
SPIKE_MULT = 3.0         # a day towers over its neighbours by this much
SLOPE_CLAMP = 0.5        # never trust a log-slope steeper than this


def clamp(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


def clean_series(daily):
    """Replace one-day spikes with the pre-spike baseline.

    A day is a spike only when it towers over its own neighbours: at least
    SPIKE_MULT times the median of the (up to) three days before it, and at
    least 50 visits above that baseline so tiny counts never trip it. The
    replacement is the baseline itself, so the series keeps its shape
    without the blip. Days are scanned oldest to newest so a spike never
    feeds the baseline of the next day.
    """
    out = list(daily)
    n = len(out)
    for i in range(1, n):
        before = out[max(0, i - 3):i]
        if not before:
            continue
        base = sorted(before)[len(before) // 2]
        if base <= 0:
            base = max(before)
        if base > 0 and out[i] > SPIKE_MULT * base and out[i] - base > 50:
            out[i] = base
    return out


def recent_level(cleaned):
    """Recency-weighted mean of the last three cleaned days."""
    tail = cleaned[-3:]
    weights = [0.5, 0.3, 0.2][-len(tail):]
    total = sum(w for w in weights)
    return sum(v * w for v, w in zip(reversed(tail), weights)) / total


def shrunk_slope(cleaned, first_day):
    """Shrunk log-linear slope over the days since release.

    OLS of log(daily + 1) on the day index, then shrunk toward 0 by the
    factor Sxx * prior_var / (Sxx * prior_var + noise_var). With 14 days
    the shrinkage is light; with 2-3 days it is heavy, which is the point:
    a two-day ramp is mostly noise. Returns 0 when there is too little
    usable history to fit anything.
    """
    pts = [(i, math.log(cleaned[i] + 1.0))
           for i in range(first_day, len(cleaned))]
    if len(pts) < 3:
        return 0.0
    n = len(pts)
    mean_t = sum(p[0] for p in pts) / n
    mean_y = sum(p[1] for p in pts) / n
    sxx = sum((p[0] - mean_t) ** 2 for p in pts)
    if sxx <= 0:
        return 0.0
    sxy = sum((p[0] - mean_t) * (p[1] - mean_y) for p in pts)
    raw = sxy / sxx
    prior_var = PRIOR_SD * PRIOR_SD
    noise_var = NOISE * NOISE
    factor = (sxx * prior_var) / (sxx * prior_var + noise_var)
    return clamp(raw * factor, -SLOPE_CLAMP, SLOPE_CLAMP)


def quality(game):
    """Staying power: favorites share + session length, z-scored."""
    visits = game["visits"]
    fav_ratio = (game["favorites"] / visits) if visits > 0 else 0.0
    z_fav = clamp((fav_ratio - FAV_MU) / FAV_SD, -3.0, 3.0)
    z_sess = clamp((game["avg_session_min"] - SESS_MU) / SESS_SD, -3.0, 3.0)
    return 0.5 * (z_fav + z_sess)


def score_game(game):
    """Breakout score, or None when the game carries no usable signal."""
    daily = game["daily_visits"]
    n = len(daily)
    if n == 0:
        return None
    first_day = max(0, n - int(game.get("days_since_release", n)))
    cleaned = clean_series(daily)
    level = recent_level(cleaned)
    if level <= 0:
        return None
    slope = shrunk_slope(cleaned, first_day)
    gap = TARGET - game["visits"]
    if gap <= 0:
        return None
    return (math.log(level) + SLOPE_W * slope + QUALITY_W * quality(game)
            - math.log(gap))


def platform_drift(games):
    """Last-day over first-day daily visits of the established games.

    Established games (25,000+ visits) are the platform's weather vane:
    when they sink, the whole week is weak. Returns 1.0 when there is no
    usable baseline rather than guessing a direction.
    """
    first_total = 0
    last_total = 0
    for g in games:
        if g["visits"] >= ELIGIBLE_MAX and g["daily_visits"]:
            first_total += g["daily_visits"][0]
            last_total += g["daily_visits"][-1]
    if first_total <= 0:
        return 1.0
    return last_total / first_total


def rank(snapshot):
    games = snapshot.get("games", [])
    scored = []
    for g in games:
        if g["visits"] >= ELIGIBLE_MAX:
            continue
        s = score_game(g)
        if s is not None:
            scored.append((s, g["id"]))
    scored.sort(key=lambda item: (-item[0], item[1]))
    best = scored[0][0] if scored else None
    if best is not None and platform_drift(games) < DRIFT_MIN \
            and best < STRONG_MIN:
        return []
    return [gid for s, gid in scored if s >= PICK_MIN][:MAX_PICKS]


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    names = [name for name in os.listdir(in_dir) if name.endswith(".in")]
    for name in sorted(names):
        case_id = name[:-3]
        with open(os.path.join(in_dir, name), "r", encoding="utf-8") as fh:
            snapshot = json.load(fh)
        picks = rank(snapshot)
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, case_id + ".out"),
                  "w", encoding="utf-8") as fh:
            json.dump({"ranked": picks}, fh)
            fh.write("\n")


if __name__ == "__main__":
    main()
