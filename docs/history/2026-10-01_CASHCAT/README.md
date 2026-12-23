# CASHCAT - period archived 2026-10-01

Written by `scripts/archive_period.py` because the recordings behind it expire
after 90 days: from then on these files are the only record of the period.

- period: 2026-09-10 00:00 -> 2026-10-01 00:00 UTC

## Replay

The variants the grid runs, scored offline by the same simulator. Rows are not
the same measurement as the grid table below: the replay starts flat and is one
continuous pass over this period at an assumed latency, while a grid row is the
running total of the whole run and may be stitched across restarts. See
`docs/DRY_RUN_GRID.md` for the fidelity limits.

- scored: 2026-09-10 00:00 -> 2026-10-01 00:00 UTC at 150 ms assumed latency
- prefix: first 4.5% sizes orders and fits recalibrated rows; frozen profiles bypass fitting
- Frozen-profile results before their original fitting/selection dates are in-sample; overlapping archives are not independent holdouts.

Exit values are hypothetical closes. Invalid rows retain stopped marks, not executed liquidation proceeds.

| variant | net P&L | fills | inventory |
| --- | ---: | ---: | ---: |
| sweep1_wide60 | +298.70 | 536 | 1575 |
| wide60 | +208.57 | 653 | 1959 |
| wide40 | +191.88 | 1698 | 1574 |
| ... | | | |
| slow15s | -152.20 | 3846 | 1459 |
| slow5s | -173.64 | 4182 | 868 |
| unguarded | -173.41 | 5017 | 676 |

## Dry-run grid

- elapsed: 267.8 h, 9 resume(s)
- feed: 0.41% down, event loss no

Exit values are hypothetical closes. Invalid rows retain stopped marks, not executed liquidation proceeds.

| variant | net P&L | fills | inventory |
| --- | ---: | ---: | ---: |
| sweep1_wide60 | +35.18 | 246 | 537 |
| wide40 | +6.55 | 759 | 1426 |
| sweep2 | -23.22 | 584 | -135 |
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

