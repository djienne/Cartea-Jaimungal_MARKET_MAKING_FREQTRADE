# CASHCAT - period archived 2026-12-23

Written by `scripts/archive_period.py` because the recordings behind it expire
after 90 days: from then on these files are the only record of the period.

- period: 2026-12-03 00:00 -> 2026-12-23 00:00 UTC

## Replay

The variants the grid runs, scored offline by the same simulator. Rows are not
the same measurement as the grid table below: the replay starts flat and is one
continuous pass over this period at an assumed latency, while a grid row is the
running total of the whole run and may be stitched across restarts. See
`docs/DRY_RUN_GRID.md` for the fidelity limits.

- scored: 2026-12-03 00:00 -> 2026-12-23 00:00 UTC at 150 ms assumed latency
- prefix: first 4.8% sizes orders and fits recalibrated rows; frozen profiles bypass fitting
- Frozen-profile results before their original fitting/selection dates are in-sample; overlapping archives are not independent holdouts.

Exit values are hypothetical closes. Invalid rows retain stopped marks, not executed liquidation proceeds.

| variant | net P&L | fills | inventory |
| --- | ---: | ---: | ---: |
| sweep1_wide60 | +134.13 | 39 | -2467 |
| wide60 | +84.73 | 58 | -2466 |
| wide40 | +78.34 | 114 | -1630 |
| ... | | | |
| unguarded | -15.56 | 1018 | -266 |
| slow5s | -46.97 | 1506 | -255 |
| slow15s | -104.47 | 2464 | 1005 |

## Dry-run grid

- elapsed: 2271.1 h, 136 resume(s)
- feed: 0.15% down, event loss no

Exit values are hypothetical closes. Invalid rows retain stopped marks, not executed liquidation proceeds.

| variant | net P&L | fills | inventory |
| --- | ---: | ---: | ---: |
| wide40 | +88.17 | 1681 | 0 |
| sweep1_wide60 | +45.05 | 511 | 0 |
| sweep2 | -9.27 | 1040 | 0 |
| ... | | | |
| slow5s | -165.87 | 5104 | -1114 |
| unguarded | -180.31 | 6822 | 595 |
| wide60 | -119.49 | 157 | -2357 |

## Files

| file | what it is |
| --- | --- |
| `replay_leaderboard.json` | every grid variant, replayed over the period |
| `replay-<variant>.json` | that variant's full session report, with the program build |
| `grid_leaderboard.json` | the grid's ranking at the moment of archiving |
| `grid_equity_curve.csv.zst` | the period's P&L curve, thinned and compressed |
| `grid_pnl_curve.png` | that curve, rendered |

