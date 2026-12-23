# CASHCAT - period archived 2026-12-03

Written by `scripts/archive_period.py` because the recordings behind it expire
after 90 days: from then on these files are the only record of the period.

- period: 2026-11-12 00:00 -> 2026-12-03 00:00 UTC

## Replay

The variants the grid runs, scored offline by the same simulator. Rows are not
the same measurement as the grid table below: the replay starts flat and is one
continuous pass over this period at an assumed latency, while a grid row is the
running total of the whole run and may be stitched across restarts. See
`docs/DRY_RUN_GRID.md` for the fidelity limits.

- scored: 2026-11-12 00:00 -> 2026-12-03 00:00 UTC at 150 ms assumed latency
- prefix: first 4.5% sizes orders and fits recalibrated rows; frozen profiles bypass fitting
- Frozen-profile results before their original fitting/selection dates are in-sample; overlapping archives are not independent holdouts.

Exit values are hypothetical closes. Invalid rows retain stopped marks, not executed liquidation proceeds.

| variant | net P&L | fills | inventory |
| --- | ---: | ---: | ---: |
| contender_flat550 | -2.14 | 46 | 0 |
| contender_flat300 | -2.53 | 46 | 0 |
| sweep1_unguarded | -2.93 | 181 | 644 |
| ... | | | |
| slow15s | -138.98 | 4791 | -7860 |
| slow5s | -160.73 | 4435 | -4573 |
| wide40 | -127.32 | 216 | -7047 |

## Dry-run grid

- elapsed: 1779.8 h, 55 resume(s)
- feed: 0.18% down, event loss no

Exit values are hypothetical closes. Invalid rows retain stopped marks, not executed liquidation proceeds.

| variant | net P&L | fills | inventory |
| --- | ---: | ---: | ---: |
| wide40 | +88.54 | 1482 | 0 |
| sweep1_wide60 | +32.64 | 456 | 0 |
| sweep1 | -9.80 | 1212 | 0 |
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

