[![make.fun · u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/imnotripper/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/imnotripper/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

# Undervisited Radar — Rank the Next Roblox Breakout

Entry for the [make.fun bounty](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4): given a snapshot of Roblox games (14 days of daily visits plus visits, favorites, session length and age), rank the under-visited games (`visits < 25,000`) most likely to reach 100,000 visits within 30 days.

## How it works

`main.py` (Python 3.13, stdlib only, deterministic) scores every eligible game with a damped-momentum model fitted on the 12 public practice snapshots (2,325 eligible games, 68 breakouts, exact 30-day outcomes known):

1. **Trend-residual spike filter.** A log-linear trend is fitted to each game's nonzero daily visits; the largest positive residual measures a one-day spike. Genuine breakouts sit on their trend (max residual ≤ 0.53 in all 12 practice weeks); spike games — one huge day, then decay — have residuals up to ~3.5. Games with max residual > 1.5 are excluded.
2. **Robust refit + shrunk slope.** The trend is refitted without the spike day, giving a robust slope and a fitted end-of-window level. The slope is shrunk for games with few nonzero days (`slope * nz / (nz + 4)`): a 2-day trend is noise, not signal.
3. **OLS ranker.** An 18-feature OLS model on log future gain (coefficients fitted offline on the practice outcomes) predicts each game's 30-day total; games are ranked by that prediction, with retention (favorites ratio, session length), headroom (`(100,000 − visits) / (30 × level)`) and week-relative normalisation (platform medians) as inputs.
4. **Week-kind gate.** The platform median week2/week1 log-ratio classifies the week: viral (≥ 0.15) → up to 10 picks, normal (≥ 0.03) → up to 5, quiet (≥ −0.06) → up to 3, no-breakout (< −0.06) → empty list. Short, high-confidence lists beat long speculative ones under the NDCG-style score, and an empty list is the only passing answer on a no-breakout week.

## Practice results (kit checker, bar 0.4)

| case | score | picks | breakouts hit | result |
|------|------:|------:|--------------:|--------|
| ex1  | 1.000 | 1     | 1 / 1         | pass (exact `["g114"]`) |
| p01  | 0.296 | 3     | 1 / 2         | fail |
| p02  | 0.469 | 3     | 1 / 2         | pass |
| p03  | 0.765 | 3     | 2 / 3         | pass |
| p04  | 0.509 | 5     | 2 / 5         | pass |
| p05  | 0.553 | 5     | 2 / 4         | pass |
| p06  | 0.398 | 5     | 3 / 7         | fail (a hair under the 0.4 bar) |
| p07  | 0.695 | 10    | 8 / 15        | pass |
| p08  | 0.855 | 10    | 8 / 14        | pass |
| p09  | 0.637 | 10    | 6 / 16        | pass |
| p10  | 1.000 | 0     | 0 / 0         | pass (empty list) |
| p11  | 1.000 | 0     | 0 / 0         | pass (empty list) |
| p12  | 1.000 | 0     | 0 / 0         | pass (empty list) |

**10/12 practice snapshots pass at bar 0.4, 3/3 no-breakout weeks passed by outputting an empty list, ex1 passes with score 1.** Mean checker score across the 9 breakout weeks: 0.575. The same 10/12 holds under leave-one-snapshot-out refitting, so the model is not overfit to any single week.

## I/O contract

File-based, not stdin/stdout. The grader runs the entry once per case with only that case mounted:

- reads `/input/<id>.in` — one JSON object: `{"snapshot_date": "YYYY-MM-DD", "games": [...]}`
- writes `/output/<id>.out` — `{"ranked": ["g123", ...]}` (at most 10 ids, each eligible and unique; empty list allowed)

For local testing, `RADAR_INPUT_DIR` / `RADAR_OUTPUT_DIR` override the paths. Runtime is ~50 ms per case (limit 2 s). No network calls, no randomness, no files read besides the snapshot.

## Files

- `main.py` — the whole entry (features, model, gate, I/O)
- `LICENSE` — MIT
