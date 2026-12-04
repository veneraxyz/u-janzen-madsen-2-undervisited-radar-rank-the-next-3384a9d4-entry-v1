# Undervisited Radar: Rank the Next Roblox Breakout

[![make.fun](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/competitions/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/veneraxyz/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4-entry-v1/rank.svg)](https://make.fun/competitions/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/veneraxyz/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4-entry-v1/reward.svg)](https://make.fun/competitions/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

A Node.js program that reads one simulated Roblox snapshot (`/input/<id>.in`)
and writes a ranked list of at most 10 under-25,000-visit games most likely to
pass 100,000 visits within the next 30 days (`/output/<id>.out`).

## How it ranks

The program scores every eligible game with a logistic model fitted on the
kit's 12 practice snapshots (fitted weights are baked into `main.ts` as
plain constants — no data file, no network, no randomness):

- **Growth that is still rising, not a faded spike.** Log-slope of daily
  visits over the last 7 post-release days (clipped), the same slope over all
  post-release days, and last-day / max-day ratio — a grower is still at its
  peak, a spike has already faded.
- **Staying power.** Favorites share and average session length, which the
  practice data show separate sustained growers from one-day spikes.
- **Distance to the goal.** How close the recent 3-day daily rate is to the
  daily rate the game would need to reach 100,000 visits in 30 days
  (breakouts cluster around a third of the needed rate and accelerate from
  there — games already above the needed rate are almost always fading
  spikes, not breakouts).
- **Age.** No practice breakout was older than 59 days at the snapshot, so
  games released 60+ days ago are excluded outright.

## Week kind and list length

The week kind is read off the platform drift of established (60+ day old)
games, the median per-game drift of those games, and the count of strong
young growers. A majority vote of the three says when a week is a
no-breakout week — then the answer is an empty list, which is the only way
to pass those tests. Otherwise the list length (1–10) is chosen to maximize
the exact expected DCG-style score under the model's probabilities
(Poisson-binomial over unpicked games, all 2^k pick subsets enumerated),
so quiet weeks get short, high-precision lists and viral weeks get full
10-pick lists.

## Run

```sh
node main.ts /input/<id>.in        # writes /output/<id>.out
```

Stdlib only, deterministic, well under the 2 s/test cap.

## License

MIT — see `LICENSE`.
