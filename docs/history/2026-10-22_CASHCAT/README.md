# CASHCAT - period archived 2026-10-22

Written by `scripts/archive_period.py` because the recordings behind it expire
after 90 days: from then on these files are the only record of the period.

- period: 2026-10-03 00:00 -> 2026-10-22 00:00 UTC

## Replay

The variants the grid runs, scored offline by the same simulator. Rows are not
the same measurement as the grid table below: the replay starts flat and is one
continuous pass over this period at an assumed latency, while a grid row is the
running total of the whole run and may be stitched across restarts. See
`docs/DRY_RUN_GRID.md` for the fidelity limits.

- scored: 2026-10-03 00:00 -> 2026-10-22 00:00 UTC at 150 ms assumed latency
- prefix: first 5.0% sizes orders and fits recalibrated rows; frozen profiles bypass fitting
- Frozen-profile results before their original fitting/selection dates are in-sample; overlapping archives are not independent holdouts.

Exit values are hypothetical closes. Invalid rows retain stopped marks, not executed liquidation proceeds.

| variant | net P&L | fills | inventory |
| --- | ---: | ---: | ---: |
| sweep1_wide60 | +45.43 | 139 | 0 |
| sweep1 | +16.00 | 273 | -106 |
| sweep2 | +2.54 | 199 | -93 |
| ... | | | |
| q3 | -126.53 | 4595 | -112 |
| slow5s | -166.29 | 8419 | -31 |
| slow15s | -171.39 | 7811 | 1370 |

## Dry-run grid

- elapsed: 771.8 h, 22 resume(s)
- feed: 0.31% down, event loss no

Exit values are hypothetical closes. Invalid rows retain stopped marks, not executed liquidation proceeds.

| variant | net P&L | fills | inventory |
| --- | ---: | ---: | ---: |
| wide40 | +26.60 | 1097 | 548 |
| sweep1_wide60 | +15.96 | 358 | 0 |
| sweep1 | -15.25 | 1050 | 265 |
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

