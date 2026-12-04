#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

Model: a damped-momentum ranker fitted on the 12 public practice snapshots
(2,325 eligible games, 68 breakouts, exact 30-day outcomes known).

  1. Trend-residual spike filter. A log-linear trend is fitted to each game's
     nonzero daily visits; the largest positive residual measures a one-day
     spike. Genuine breakouts sit ON their trend (max residual <= 0.53 in all
     12 practice weeks); spike games (one huge day, then decay) have residuals
     up to ~3.5. Games with max residual > 1.5 are excluded.
  2. Robust refit. The trend is refitted without the spike day, giving a
     robust slope and a fitted end-of-window level. The slope is shrunk for
     games with few nonzero days (slope * nz / (nz + 4)): a 2-day trend is
     noise, not signal. A 30-day gain is predicted by an OLS model
     (18 features, coefficients fitted offline on the practice outcomes) on
     log future gain; the score is that prediction.
  3. Week-kind gate. The platform median week2/week1 log-ratio classifies the
     week: viral (>= 0.15) -> up to 10 picks, normal (>= 0.03) -> up to 5,
     quiet (>= -0.06) -> up to 3, no-breakout (< -0.06) -> empty list. Short,
     high-confidence lists beat long speculative ones under the NDCG-style
     score, and an empty list is the only passing answer on a no-breakout week.

I/O (file-based, NOT stdin/stdout): reads /input/<id>.in, writes
/output/<id>.out. RADAR_INPUT_DIR / RADAR_OUTPUT_DIR override the paths for
local testing only; the grader mounts the real /input and /output.

Stdlib only. Deterministic: pure arithmetic, ties broken by game id.
"""
import json
import math
import os
import sys

# --- OLS coefficients (fitted offline on the 12 practice snapshots) --------
# Feature order in _score(): const, log_level_fit, slope_eff, logratio,
# sustained, fav, sess, log_age, log_visits, resid_max, resid_last,
# log_last3x, log_level_rel, slope_eff_rel, nz1, log_last1, log_req_mult,
# slope_eff * log_level_fit.
# slope_eff = slope_r * nz / (nz + 4): a trend slope fitted on very few
# nonzero days is noisy, so it is shrunk toward zero for young games.
# (Without the shrinkage, steep 2-4-day-old games were systematically
# over-ranked and cost p02 and p06 their pass; with it the practice set
# scores 10/12 at bar 0.4, identical in-sample and leave-one-snapshot-out.)
BETA = [
    8.192436, 2.694305, 5.530767, -0.056998, 0.588531, 2.016619,
    0.008324, 0.033111, -0.119576, 0.138457, 2.220172, -0.352886,
    0.296363, -6.046166, 0.313377, -1.973970, -0.422372, 1.025412,
]

SPIKE_CUT = 1.5        # exclude games whose max trend residual exceeds this
GATE_VIRAL = 0.15      # platform median logratio -> up to 10 picks
GATE_NORMAL = 0.03     # platform median logratio -> up to 5 picks
GATE_QUIET = -0.06     # platform median logratio -> up to 3 picks; below -> empty


def _median(xs):
    xs = sorted(xs)
    m = len(xs)
    if m == 0:
        return 0.0
    return xs[m // 2] if m % 2 else 0.5 * (xs[m // 2 - 1] + xs[m // 2])


def _log_slope(days):
    """Least-squares slope of log(d + 1) over the given daily counts."""
    n = len(days)
    if n < 2:
        return 0.0
    xs = list(range(n))
    ys = [math.log(v + 1.0) for v in days]
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    return num / den if den else 0.0


def _ols_fit(pts):
    """Fit log(d+1) = a + s*j over (day, log-value) points; None if < 2 pts."""
    m = len(pts)
    if m < 2:
        return None
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    mx = sum(xs) / m
    my = sum(ys) / m
    num = sum((x - mx) * (y - my) for x, y in pts)
    den = sum((x - mx) ** 2 for x in xs)
    s = num / den if den else 0.0
    return s, my - s * mx


def _features(g):
    """Per-game features from the 14 daily counts + the 3 scalar fields."""
    d = [max(0, int(v)) for v in g.get("daily_visits") or []]
    n = len(d)
    visits = max(0, int(g.get("visits") or 0))
    fav = max(0, int(g.get("favorites") or 0))
    sess = float(g.get("avg_session_min") or 0)
    age = max(1, int(g.get("days_since_release") or 1))
    nz = sum(1 for v in d if v > 0)

    # week split (first/second half) log-ratio and recent-week slope
    half = n // 2
    w1 = sum(d[:half])
    w2 = sum(d[half:])
    logratio = math.log((w2 + 1.0) / (w1 + 1.0))
    slope = _log_slope(d[-7:]) if n >= 2 else 0.0

    # sustained = mean(last 3 days) / max day
    mx = max(d) if d else 0
    last3 = sum(d[-3:]) / min(3, n) if n else 0.0
    sustained = (last3 / mx) if mx > 0 else 0.0

    # trend fit on nonzero days; max positive residual = spike measure
    pts = [(j, math.log(v + 1.0)) for j, v in enumerate(d) if v > 0]
    fit = _ols_fit(pts)
    resid_max = 0.0
    spike_day = -1
    if fit:
        s, a = fit
        for j, y in pts:
            r = y - (a + s * j)
            if r > resid_max:
                resid_max = r
                spike_day = j
    # robust refit without the spike day (only when it is a real outlier)
    fit2 = fit
    if fit and resid_max > 0.8:
        pts2 = [p for p in pts if p[0] != spike_day]
        f2 = _ols_fit(pts2)
        if f2:
            fit2 = f2
    if fit2:
        s2, a2 = fit2
        level_fit = math.exp(a2 + s2 * (n - 1)) - 1.0
        slope_r = s2
    else:
        level_fit = float(d[-1]) if d else 0.0
        slope_r = 0.0
    # last-3 mean excluding the spike day
    tail_ex = [v for j, v in enumerate(d[-3:], start=n - 3) if j != spike_day]
    last3x = sum(tail_ex) / len(tail_ex) if tail_ex else 0.0
    # residual of the last day against the first (unrefitted) trend
    resid_last = 0.0
    if fit and d and d[-1] > 0:
        s, a = fit
        resid_last = math.log(d[-1] + 1.0) - (a + s * (n - 1))

    return {
        "id": str(g.get("id")),
        "visits": visits,
        "nz": nz,
        "fav": fav / max(visits, 1),
        "sess": sess,
        "age": age,
        "logratio": logratio,
        "slope": slope,
        "sustained": sustained,
        "resid_max": resid_max,
        "slope_r": slope_r,
        "level_fit": max(level_fit, 0.0),
        "last3x": last3x,
        "resid_last": resid_last,
        "last1": float(d[-1]) if d else 0.0,
    }


def _score(f, plat_ll, plat_slope):
    ll = math.log(max(f["level_fit"], 1.0))
    req = (100000 - f["visits"]) / (30.0 * max(f["level_fit"], 1.0))
    # shrink the robust trend slope for games with few nonzero days
    slope_eff = f["slope_r"] * f["nz"] / (f["nz"] + 4.0)
    x = [
        1.0,
        ll,
        slope_eff,
        f["logratio"],
        f["sustained"],
        f["fav"],
        f["sess"],
        math.log(f["age"]),
        math.log(max(f["visits"], 1)),
        f["resid_max"],
        f["resid_last"],
        math.log(max(f["last3x"], 1.0)),
        ll - plat_ll,
        slope_eff - plat_slope,
        1.0 if f["nz"] <= 1 else 0.0,
        math.log(max(f["last1"], 1.0)),
        math.log(max(req, 0.05)),
        slope_eff * ll,
    ]
    return sum(b * v for b, v in zip(BETA, x))


def rank(snapshot):
    """Return the ordered list of game ids to output for one snapshot."""
    games = snapshot.get("games") or []
    if not isinstance(games, list) or not games:
        return []
    allf = [_features(g) for g in games if isinstance(g, dict)]
    if not allf:
        return []
    # week-kind gate from the platform median week2/week1 log-ratio
    plat_lr = _median([f["logratio"] for f in allf])
    if plat_lr < GATE_QUIET:
        return []
    if plat_lr >= GATE_VIRAL:
        k = 10
    elif plat_lr >= GATE_NORMAL:
        k = 5
    else:
        k = 3
    plat_ll = _median([math.log(max(f["level_fit"], 1.0)) for f in allf])
    plat_slope = _median([f["slope_r"] for f in allf])
    scored = []
    for f in allf:
        if f["visits"] >= 25000:  # ineligible
            continue
        if f["resid_max"] > SPIKE_CUT:  # one-day spike, then decay
            continue
        scored.append((_score(f, plat_ll, plat_slope), f["id"]))
    scored.sort(key=lambda t: (-t[0], t[1]))
    return [gid for _, gid in scored[:k]]


def main():
    in_dir = os.environ.get("RADAR_INPUT_DIR", "/input")
    out_dir = os.environ.get("RADAR_OUTPUT_DIR", "/output")
    case_id = None
    if len(sys.argv) > 1:
        cand = os.path.join(in_dir, sys.argv[1] + ".in")
        if os.path.isfile(cand):
            case_id = sys.argv[1]
    if case_id is None:
        try:
            names = sorted(fn for fn in os.listdir(in_dir) if fn.endswith(".in"))
        except OSError:
            names = []
        if not names:
            return 0
        case_id = names[0][:-3]
    try:
        with open(os.path.join(in_dir, case_id + ".in"), "r", encoding="utf-8") as fh:
            snapshot = json.load(fh)
    except Exception:
        snapshot = {}
    try:
        picks = rank(snapshot if isinstance(snapshot, dict) else {})
    except Exception:
        picks = []
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, case_id + ".out"), "w", encoding="utf-8") as fh:
        json.dump({"ranked": picks}, fh)
        fh.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
