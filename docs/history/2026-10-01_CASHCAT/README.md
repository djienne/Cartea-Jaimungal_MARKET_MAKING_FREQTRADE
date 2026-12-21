# CASHCAT - period archived 2026-10-01

Written by `scripts/archive_period.py` because the collector keeps only
a retention-limited window of CASHCAT tape and this window would otherwise be deleted. A replay can only score a
window while its Parquet shards exist, so once this period rolls off the tape
these files are the only remaining record of it.

## Provenance

- tape scored: **45.2 days** (2026-08-16 21:59 -> 2026-10-01 02:30 UTC), 43563 shards
- grid curve sliced from: 2026-09-10 00:00 UTC
- build: `unknown`

The two windows differ on purpose. The replay scores the whole tape on disk, so
consecutive archives overlap and a skipped cycle still loses nothing; the grid
curve covers only the period since the last archive. Run boundaries remain explicit
through `run_started_ms`; archive periods do not overlap.

## Replay

The same variants the grid ran, scored offline by the same simulator over the
window above. Rows are directly comparable to the grid table below, but they are
not the same measurement: the replay is one continuous pass at an assumed
latency, while a grid row may be stitched across restarts. See
`docs/DRY_RUN_GRID.md` for the fidelity limits.

- **the replay failed**; see `replay_FAILED.log`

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
| `replay_leaderboard.json` | every grid variant, replayed over the tape above |
| `replay-<variant>.json` | that variant's full session report |
| `grid_leaderboard.json` | the grid's ranking at the moment of archiving |
| `grid_equity_curve.csv.zst` | the period's P&L curve, thinned and compressed |
| `grid_pnl_curve.png` | that curve, rendered |

