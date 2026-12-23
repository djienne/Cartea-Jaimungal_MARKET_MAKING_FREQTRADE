# Period archive — what survives the 90-day recordings

The shared Hyperliquid recordings (`HYPERLIQUID_DATA/data/hub`) are kept 90 days.
A replay can only score a window while its Parquet shards exist, so once a period
expires **no replay can ever be run against it again** — not more cheaply, not at
all. The dry-run grid expires too: its event logs rotate at ~34 days.

Every 21 days `scripts/archive_period.py` writes one directory here with a full
replay and the grid's P&L curve for the period. The replay runs in a throwaway
container from the grid's own image, on one core. If it fails, the period keeps a `replay_FAILED.log` and every later
nightly run retries it until it succeeds or its recordings expire. Due-ness is
read from the newest directory on disk, not a sleep timer, so a reboot cannot
reset the countdown.

These files are committed. That is the point: they are the only durable record
of a window whose raw data is gone.

## Layout

`<YYYY-MM-DD>_<SYMBOL>/`, dated by when it was archived:

| file | what it is |
|---|---|
| `README.md` | period, headline numbers — **start here** |
| `replay_leaderboard.json` | every grid variant, replayed over the period |
| `replay-<variant>.json` | that variant's full session report, with the program build |
| `grid_leaderboard.json` | the live grid's ranking at that moment |
| `grid_equity_curve.csv.zst` | the period's P&L histories, 15-min, zstd; `run_started_ms` keeps run boundaries |
| `grid_pnl_curve.png` | that curve, rendered |

Each period's `README.md` is generated and carries the replay's leaderboard and
the grid's top and bottom rows — enough to read the period without decompressing
anything. `2026-08-30_CASHCAT/` predates this layout: it holds only a README and
a grid leaderboard, its Python sweep having been retired with that engine.

## One window

The replay and the grid curve cover the same span: from the previous archive's
date to this one's, so archives concatenate into one timeline without overlap.
The replay reads one more day before it, only to fit the model and size the
orders. (Until 2026-09-10 the replay scored the whole tape on disk, and archives
overlapped.) `2026-10-22_CASHCAT/` starts one day late, because the shared
recordings begin on 2026-10-01 at 22:00 UTC.

## Reading a curve

```
zstd -d 2026-08-30_CASHCAT/grid_equity_curve.csv.zst -c | head
python scripts/grid_pnl_curve.py --history <the decompressed csv> --out /tmp/curve.png
```

The columns are the grid's own `equity_history.csv` schema, thinned to one row
per variant per 15 minutes. Full resolution is 60 s and roughly 0.1 GB/month at
the current grid size—too much to commit every three weeks. Each scientific run
stores its full-resolution file under
`rust_live/reports/grid_live/runs/<run-id>/`; unlike event logs, those files are
not rotated.

## Scope

Every instrument with both `rust_live/config/<symbol>_dryrun_realistic.toml` and
`grid_<symbol>.toml` is archived; today that is CASHCAT alone.

## The one manual step

`archive_period.py` writes here but **does not commit**, so nothing pushes on
its own. It logs an uncommitted-history reminder; use `git status` to see the
exact paths.

The cadence is a Windows scheduled task, **`MM CASHCAT period archive`**, which
fires `archive_period.py` daily at 04:30 and appends to
`rust_live/reports/archive_period.log`. The script decides due-ness itself, so a
missed day costs nothing. It needs Docker running and the grid's image.

```powershell
Get-ScheduledTaskInfo -TaskName "MM CASHCAT period archive"   # LastTaskResult 0 is healthy, 1 = a replay is missing
```

Nothing else notices if that task is removed. The first sign would be a window
that rolled off unarchived, which is exactly the failure this directory exists
to prevent, so check the task or `git log docs/history` if you are unsure the
last cycle ran.

```
git add docs/history && git commit && git push
```
