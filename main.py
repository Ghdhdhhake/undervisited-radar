#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot JSON per *.in file from the input directory and writes a
ranked list of at most 10 eligible game ids (visits < 25,000) expected to pass
100,000 visits within 30 days, as {"ranked": [...]}.

Method: a logistic-regression forecaster fitted on the 12 public practice
snapshots. Features combine per-game growth/quality signals (recent level,
growth vs. its own base, activity variability, session length, favorites
share, age, distance to 100k) with week-level platform signals (split-half
platform growth and the median eligible-game growth), plus interactions.
A week gate returns an empty list on dead weeks where nothing breaks out.

Python 3.13 standard library only. No network, no randomness, no clock
reads: the output is fully deterministic for a given input.
"""

import json
import math
import os
import sys

# ---------------------------------------------------------------------------
# Fitted logistic-regression parameters (fit on the 12 public practice
# snapshots). Features are standardized with MU/SD before scoring.
# ---------------------------------------------------------------------------

MU = [
    1.984049, 0.248641, 0.316472, 0.228367, 13.89871, 0.052467,
    1.551636, 3.000618, 1.258641, 1.042492, 0.45886, 0.852258,
    0.08613, 0.022082, 0.924586, 1.343579, 0.132862, 5.410133,
    0.867821, 0.187597, 0.072413, 2.481003, 2.013167, 0.083686,
    0.319415,
]
SD = [
    0.7223, 0.552037, 0.342054, 0.270075, 7.748136, 0.029847,
    0.686942, 0.752863, 0.26621, 0.281648, 0.213835, 0.287697,
    0.07056, 0.05914, 0.611559, 0.865999, 0.319852, 1.174451,
    0.8429, 0.293591, 0.190319, 1.097277, 0.872049, 0.259479,
    0.226734,
]
W = [
    0.370508, 0.3718, 0.510428, -0.892347, 0.749383, 0.756667,
    -0.052819, -0.300113, 0.426043, 0.555266, -0.017201, 0.708884,
    -0.230944, 1.19628, 1.371829, 0.920638, -0.144713, -1.055876,
    -0.666386, -1.186322, 0.573626, -0.538942, 0.00424, -0.077062,
    -0.661639,
]
BIAS = -5.912568

ELIGIBLE_VISITS = 25000
TARGET_VISITS = 100000
PICK_THRESHOLD = 0.15
MAX_PICKS = 10
MIN_PICKS = 3
GATE_PLAT = 1.08
GATE_ELIGMED = 1.05


def median(values):
    """Middle value; average of the two middles when the count is even."""
    vals = sorted(values)
    n = len(vals)
    if n == 0:
        return 0.0
    mid = n // 2
    if n % 2:
        return float(vals[mid])
    return (vals[mid - 1] + vals[mid]) / 2.0


def pop_std(values, mean):
    """Population standard deviation around a given mean."""
    if not values:
        return 0.0
    return math.sqrt(sum((v - mean) ** 2 for v in values) / len(values))


def week_features(games):
    """Split-half platform growth over ALL games in the snapshot.

    plat: total second-half daily visits / total first-half daily visits.
    elig_med: median over all games of (second-half sum + 1) / (first-half sum + 1).
    """
    first_total = 0.0
    second_total = 0.0
    ratios = []
    for game in games:
        d = game.get("daily_visits")
        if not isinstance(d, list) or not d:
            continue
        h = len(d) // 2
        first = sum(d[:h])
        second = sum(d[h:])
        first_total += first
        second_total += second
        ratios.append((second + 1.0) / (first + 1.0))
    if first_total > 0:
        plat = second_total / first_total
    elif second_total > 0:
        plat = float(second_total)
    else:
        plat = 1.0
    elig_med = median(ratios) if ratios else 1.0
    return plat, elig_med


def game_features(game, plat, elig_med):
    """The 25 features for one eligible game, in the fixed order."""
    d = game["daily_visits"]
    n = len(d)
    visits = game["visits"]

    last3 = d[-3:]
    recent = median(last3) if n >= 3 else median(d)
    if n >= 10:
        base = median(d[-10:-3])
    elif n > 3:
        base = median(d[:-3])
    else:
        base = recent

    act = [x for x in d[-7:] if x > 0]
    if len(act) >= 2:
        mean_a = sum(act) / len(act)
        cv_a = pop_std(act, mean_a) / max(mean_a, 1.0)
    else:
        cv_a = 1.0

    mean3 = sum(last3) / len(last3)
    cv3 = pop_std(last3, mean3) / max(mean3, 1.0)
    spike3 = min(max(last3) / max(recent, 1.0), 2.0)
    last1r = min(d[-1] / max(recent, 1.0), 2.0)

    if len(act) >= 2:
        pairs = zip(act, act[1:])
        mono = sum(1 for a, b in pairs if b > a) / (len(act) - 1)
    else:
        mono = 0.5

    fav = game["favorites"] / max(visits, 1)
    needed = TARGET_VISITS - visits

    log_recent = math.log10(recent + 1.0)
    log_growth = min(
        max(math.log10(recent + 1.0) - math.log10(base + 1.0), -1.0), 1.5
    )
    sess = float(game["avg_session_min"])
    log_age = math.log10(game["days_since_release"])
    log_needdays = math.log10(needed / max(recent, 1.0))
    active_frac = sum(1 for x in d if x > 0) / n
    log_plat = math.log10(max(plat, 1e-6))
    log_eligmed = math.log10(max(elig_med, 1e-6))

    lr = log_recent
    lg = log_growth
    cva = cv_a
    lnd = log_needdays
    sp = spike3
    l1r = last1r
    old = max(0.0, log_age - math.log10(60))
    veryyoung = max(0.0, math.log10(8) - log_age)

    return [
        log_recent, log_growth, cv_a, cv3, sess, fav, log_age, log_needdays,
        spike3, last1r, mono, active_frac, log_plat, log_eligmed,
        lr * mono, lr * (1.0 - cva), lg * mono, lnd * lr, sess * fav,
        old, veryyoung, sp * lr, l1r * lr, cva * lg, mono * (1.0 - cva),
    ]


def breakout_probability(features):
    """Logistic score of the standardized feature vector."""
    score = BIAS
    for i in range(len(W)):
        score += W[i] * (features[i] - MU[i]) / SD[i]
    if score >= 0:
        return 1.0 / (1.0 + math.exp(-score))
    exp_score = math.exp(score)
    return exp_score / (1.0 + exp_score)


def rank_snapshot(snapshot):
    """Return the ranked list of game ids for one snapshot dict."""
    games = snapshot.get("games")
    if not isinstance(games, list):
        return []

    plat, elig_med = week_features(games)

    # Week gate: a dead week where nothing breaks out -> empty list.
    if plat < GATE_PLAT and elig_med < GATE_ELIGMED:
        return []

    scored = []
    for game in games:
        try:
            if not isinstance(game, dict):
                continue
            visits = game["visits"]
            if not isinstance(visits, (int, float)) or visits >= ELIGIBLE_VISITS:
                continue
            # Defensive field check: a game missing any field we need is
            # treated as ineligible rather than crashing the run.
            for key in ("favorites", "avg_session_min",
                        "days_since_release", "daily_visits"):
                if key not in game:
                    raise KeyError(key)
            d = game["daily_visits"]
            if not isinstance(d, list) or not d:
                raise ValueError("empty daily_visits")
            if not all(isinstance(x, (int, float)) for x in d):
                raise ValueError("non-numeric daily_visits")
            features = game_features(game, plat, elig_med)
            p = breakout_probability(features)
            scored.append((game["id"], p))
        except (KeyError, TypeError, ValueError, OverflowError):
            continue

    if not scored:
        return []

    # Rank by probability descending; ties break by id ascending.
    scored.sort(key=lambda item: (-item[1], item[0]))

    picks = [gid for gid, p in scored if p >= PICK_THRESHOLD][:MAX_PICKS]
    if len(picks) < MIN_PICKS:
        for gid, _p in scored:
            if len(picks) >= MIN_PICKS:
                break
            if gid not in picks:
                picks.append(gid)
    return picks


def process_file(in_path, out_path):
    """Read one snapshot, write its answer JSON (always valid JSON)."""
    try:
        with open(in_path, "r", encoding="utf-8") as fh:
            snapshot = json.load(fh)
        ranked = rank_snapshot(snapshot)
    except Exception:
        ranked = []
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump({"ranked": ranked}, fh)
        fh.write("\n")
    try:
        os.chmod(out_path, 0o644)
    except OSError:
        pass


def main(argv):
    # argv[1] / argv[2] override the input / output dirs when given;
    # either may be given on its own, the other falling back to env/default.
    input_dir = argv[1] if len(argv) > 1 else os.environ.get(
        "MAKEFUN_INPUT_DIR", "/input")
    output_dir = argv[2] if len(argv) > 2 else os.environ.get(
        "MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(output_dir, exist_ok=True)
    try:
        names = sorted(os.listdir(input_dir))
    except OSError:
        return 0
    for name in names:
        if not name.endswith(".in"):
            continue
        in_path = os.path.join(input_dir, name)
        if not os.path.isfile(in_path):
            continue
        stem = name[:-3]
        out_path = os.path.join(output_dir, stem + ".out")
        process_file(in_path, out_path)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
