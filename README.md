[![Make Fun](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![Rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/misteriousas1-ui/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![Reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/misteriousas1-ui/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

# Undervisited Radar — spike-robust breakout forecaster

Entry for [Undervisited Radar: Rank the Next Roblox Breakout](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4) ($500, top 15 paid).

The program reads one snapshot of Roblox game records and writes a ranked
shortlist (at most 10) of the games under 25,000 total visits most likely to
pass 100,000 visits within the following 30 days.

## How it works

A breakout is a game whose **sustained** daily level is already high, whose
daily visits keep climbing, and whose players actually stay — not a game
carried by one loud day:

- **Spike-robust level.** A day only counts as a spike when it towers over
  its own neighbours (3x the pre-spike baseline). Spiked days are replaced
  by that baseline; the level is a recency-weighted mean of the last three
  cleaned days.
- **Shrunk log-linear slope.** Least squares of log(daily + 1) on the day
  index, shrunk toward zero with a Bayesian prior (sd 0.10, noise 0.35),
  so short or noisy histories get no wild slopes.
- **Staying power.** Favorites share and session length, z-scored against
  the typical game, averaged and clamped.
- **Score** = ln(level) + 8 · slope + 0.35 · quality − ln(100,000 − visits).
  Picks are every eligible game scoring at least −4.0, best first.
- **No-breakout rule.** When the platform is drifting down (established
  games' last day under 0.88x their first) and no candidate scores at
  least 2.5, the answer is the empty list — a week where nothing breaks
  out is passed only by picking nothing.

## Run

Python 3.13, standard library only, deterministic, well inside the
2-second-per-case cap (~50 ms per case locally).

```sh
MAKEFUN_INPUT_DIR=/input MAKEFUN_OUTPUT_DIR=/output python3 -P -s main.py
```

It reads the single `*.in` file in the input dir and writes `<id>.out`
as `{"ranked": [...]}`.

## Practice results (house checker, bar 0.4; ex1 bar 1.0)

12 of 13 public examples pass: ex1 1.0000, p02 0.4693, p03 0.5531,
p04 0.6164, p05 0.5856, p06 0.5435, p07 0.6281, p08 0.9364, p09 0.7421,
p10/p11/p12 1.0000 (empty lists, correctly). The one miss is p01
(0.2961), a quiet week whose second breakout is a flat-at-snapshot game
that only starts rising after the snapshot — nothing in the data shows it.

## License

MIT — see [LICENSE](LICENSE).
