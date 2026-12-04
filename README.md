# Undervisited Radar

[![make.fun bounty](https://img.shields.io/badge/make.fun-bounty-blue)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

A logistic-regression forecaster that ranks the Roblox games most likely to pass 100,000 visits within 30 days, among games under 25,000 visits. Each eligible game is scored on growth and quality signals — recent visit level, growth against its own base, activity variability, session length, favorites share, age, and distance to 100k — combined with week-level platform signals (split-half platform growth and the median eligible game's growth) and their interactions. Picks need a breakout probability of at least 0.15 (at least 3 picks, at most 10), and a week gate returns an empty list on dead weeks where the platform is shrinking and nothing breaks out.

## How to run

```sh
python3 main.py
```

Reads every `*.in` snapshot from `MAKEFUN_INPUT_DIR` (default `/input`) and writes the matching `*.out` answers to `MAKEFUN_OUTPUT_DIR` (default `/output`). The input and output directories can also be given as arguments: `python3 main.py <input_dir> <output_dir>`.

Python 3.13 standard library only, no network, deterministic.
