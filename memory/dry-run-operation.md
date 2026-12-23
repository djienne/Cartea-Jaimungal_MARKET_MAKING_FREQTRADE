---
name: dry-run-operation
description: How to run the Rust market-making dry run and grid, and the runtime gotchas that bite
metadata:
  type: project
---

**Current stack only.** Historical trader code and operating notes are available
at tag `freqtrade-trader-final`; they are intentionally omitted here.

## What runs

The trader is `rust_live/`. **The grid is a compose service** as of 2026-08-30
(`docker-compose.yml` at the repo root, container `mm-grid-dryrun`); the other
modes are still run by hand.

```
docker compose up -d                 # the dry-run grid alone; never live trading
docker compose logs -f               # watch it
docker compose stop                  # SIGINT, 60 s grace, teardown runs

mm-live --config config/cashcat_dryrun_realistic.toml dry-run
mm-live --config config/cashcat.toml live          # real money, explicit, gated
```

**The grid is the only service in that file** since 2026-09-10. The period archive
is a scheduled task that replays in a `docker run --rm` container from the grid's
image. From 2026-10-22 to 2026-12-23 every archive replay failed unnoticed: it
needed a host binary that was gone and read a tape that had stopped on 2026-10-09.
Failures are now retried nightly and the task returns 1 — `docs/history/README.md`.

**A replay in a container must be `docker run --rm`.** The image inherits the
compose labels of whichever service last built it (`service=cashcat-live`), so
a leftover `docker run` container shows in Docker Desktop as a stopped
"cashcat-live" -- 17 of them on 2026-09-13. The scheduled task "MM CASHCAT
container janitor" (`scripts/Remove-StaleMmContainers.ps1`, hourly + at logon)
removes finished mm-live containers older than an hour, never `cashcat-live` or
`mm-grid-dryrun`; re-register with `-Register` if the task ever goes missing.

Containerised after the 2026-08-27 reboot loss (66 h unnoticed); the compose
header explains the three mechanisms (`restart`, `stop_signal`, healthcheck +
autoheal). Registered in `../folder_list.txt` so `start_all.bat` brings it up.

**A restart continues the run, it does not start a new one.** The grid
checkpoints every configured variant to `<out-dir>/grid_state.json` every stats
tick, and on startup resumes from it: equity, inventory, fills, drawdown,
markouts and the elapsed clock all carry forward, so a reboot costs a gap rather
than the run.

Three things bound that, and they are the point rather than an afterthought:

- **The interruption is NOT counted as feed downtime.** Feed downtime measures
  blindness *while quoting*; a stopped process has none of that. It lives in
  `resumed_downtime_ms` instead and the rendered table prints `[RESUMED]`.
- **The carry window (900 s)**, and why it exists (any gap resumes since 2026-09-07):
  `docs/DRY_RUN_GRID.md` "Checkpoint recovery".
- **An edited config or grid spec continues the run** (since 2026-09-07); the
  changed rows are counted and printed under the table as `[RECONFIGURED]`.
  An incompatible checkpoint refuses startup. A fresh experiment requires the
  explicit `dry-run-grid --initialize` command in an empty output directory,
  followed by normal service startup; it never overwrites existing history.

The user-requested reset on 2026-09-19 UTC created `run-1789857749175` for all
22 rows. Its zero-account checkpoint is at `runs/<run_id>/initial_state.json`;
actual service startup was 22:46:39 UTC. Initial sizes were recalculated:
`sweep1_flat300` now uses 798 units (previous run: 636). Use this new checkpoint
and startup calibration for subsequent comparisons. The old grid directories
are inactive under `reports/grid_reset_20260920/inactive-old-grid`: automatic
review blocked their deletion, so they were moved aside without being destroyed.

**Container paths are load-bearing.** Configs set
`data_dir = "../../scripts/HL_data"`, resolved relative to the *config file*,
not the CWD. So configs at `/opt/mm/config` require the tape at
`/opt/scripts/HL_data`. Move one without the other and calibration dies with
"no usable price data under ...". The grid calibrates from that tape at startup,
so the mount is required, not optional.

## Collectors — separate, and must stay that way

Not operated from this repo. `hl-cashcat-collector` (CASHCAT alone, long
retention — `CASHCAT_RETENTION_MINUTES` in the compose file) and `hl-collector`
(short-retention controls) live in `HYPERLIQUID_DATA/docker-compose.yml` and write to the shared data
tree, reachable here as the `scripts/HL_data` junction.

**Their `SYMBOLS` lists must stay disjoint** or every trade lands on disk twice
(2026-08-16). Trade-id dedup now protects calibration, and the expected
replay-backfill drop rate is in `docs/DATA_COLLECTION.md`.

**`scripts/` is their Docker build context** (`hyperliquid_data_collector.py`,
`run_collector.py`, `Dockerfile` — do not move or rename them). After touching
it rebuild both collectors: `scripts/README.md` "Updating".

Collector websocket expiry (a ~3 h close frame the SDK never recovers from) was
fixed 2026-08-19 (945648e): `scripts/README.md` "Websocket expiry".

## Gotchas that bite

**Docker Desktop must run on the WSL 2 engine.** The 4.89 upgrade (2026-09-05)
silently switched the backend to Docker VMM, whose virtiofs sharing wedged under
the fleet's load: every bind mount stalled and `docker stop`/`exec` hung. Fix:
`settings-store.json` `UseLibkrun=false`, `WslEngineEnabled=true`, then
`docker desktop restart`. Keep bind mounts, never named volumes for reports.

**Rebuilding while the grid runs used to fail** with `Access is denied. (os
error 5)`, because the running `mm-live.exe` held the binary. Containerizing
removed that: the build happens in the image, so `docker compose build` never
contends with a live run. The bare-process modes still have it, and `mm-live
replay` is one of them again — a long `--all-variants` run holds the binary, so
`cargo build` will fail until it finishes.

**Logs come from Docker now**, not a shell redirect — `docker compose logs -f`,
capped at 3 × 10 MB. The old `... > reports/grid_live/run.log` pattern also only
redirected *stdout*; panics go to stderr and would have been lost.

**Feed health is logged on change, not on a timer.** A `grid feed health` line
appears when `reconnects`, `feed_gaps` or `replayed_trades_ignored` moves, plus
a floor of one line per ten minutes. So `trade_prints` in that line is stale by
design; it is a snapshot from the last time a health counter moved, not a live
count.

**An outage that is still open used to be invisible in that line** — those three
counters are only written when a gap *closes*. On 2026-08-26 the feed was down
for 19.65 h and the line printed 117 byte-identical copies of
`reconnects=28 feed_gaps=27 feed_downtime_ms=282835`; the only tell was
`trade_prints` frozen, which you had to diff consecutive lines to see. Fixed
2026-08-30: the line now carries `feed_down_for_ms`, switches to `WARN` and a
60 s floor while down, and fires the moment the feed drops. So a
`grid feed health` at `INFO` genuinely means the feed is up.

**The feed never invalidates a run** (since 2026-09-07; before that a 60 s
gap or 5% downtime did, and `feed_failures` existed). `feed_health` in
`leaderboard.json` carries the counters so a short measurement reads as one.

**Check a run is alive with `mm-live grid-health`**, not by looking for a
process — that is what the container healthcheck runs. Liveness alone is not
enough: through the 19.65 h blackout the process was healthy and rewriting the
leaderboard every five seconds. `grid-health` fails on a stale
`generated_at_ms` *or* a long `feed_down_for_ms`.

**Replayed trades are expected, not a fault.** The venue replays history on
every subscribe — measured 27 prints on connect against 13 live ones, then a
further ~30 on each reconnect. `replayed_trades_ignored` rising while
`feed_gaps` stays flat is the system working.

**Disk is now bounded, and the bound is on the event logs.** A pre-ALO 46.4 h
run measured 0.31 MB/h per variant compressed, about 5 GB/month for the
current 22-row spec; the rate varies with event mix. `--log-max-mb` (64) and
`--log-keep` (3) cap each variant at 256 MB, so the current ceiling is **about
5.5 GiB total** (~34 days at that measured rate). A
rotation logs what it deleted; it never drops a generation silently.

**The checkpoint does not grow with run duration.** `grid_state.json` and its
`.bak` are overwritten in place. Size depends on the configured variants and
diagnostic buckets (about 170 KB per generation for the current spec).

**`equity_history.csv` is the one thing still unbounded**, roughly 0.1 GB/month
at the current grid size. It lives under
`<out-dir>/runs/<grid_state.run_id>/`, alongside that run's event logs; the root
leaderboard remains only the latest pointer. This history is the primary P&L
curve and is intentionally retained.

**`equity_history.csv` is append-only across restarts** and stamps
`run_started_ms`. Since resume landed, a restart *keeps* the original
`run_started_ms`, so the curve is genuinely continuous rather than two runs in
one file — a change of that value now marks a real boundary (a refused resume:
gap too long, or an edited spec), which is exactly when you do want to split.

## Calibration

`mm-live calibrate` solves κ/λ/ε and the HJB surface over Parquet history. The
Python estimators (`estimate_all.py`, `get_{kappa,lambda,epsilon}.py`) are kept
as optional offline analysis; Rust execution and its tests do not require
Python, and the trader does not consume those JSON snapshots. See
`../docs/UNITS.md` before changing φ or α.

## Replay is Rust, and native

The Python replay and its staged sweep were deleted on 2026-09-10. Scoring a
parameter set offline is `mm-live replay`; validate in Docker with a separate
image tag and report directory:

```
mm-live --config config/cashcat_dryrun_realistic.toml replay \
  --grid config/grid_cashcat.toml --all-variants --train-fraction 0.05 \
  --board replay_leaderboard.json
mm-live ... replay --grid ... --against-live reports/grid_live/leaderboard.json
```

**Pass `--from`/`--to` for anything but a spot check.** Without a range it
replays the config's `calibration.window_minutes` — two hours — ending at the
newest shard, which on a 24-day tape fails closed on `InsufficientData` rather
than scoring what you meant. `archive_period.py` hit exactly that.

It writes the same schema as the live `leaderboard.json`; the viewer prints
`REPLAY (not a live run)` when a board carries the `replay` key. What was lost
with the Python engine is the staged parameter *search* — in Rust the search
space is the grid spec, so a new parameter set is a new variant row. Why the two
boards are comparable and where they are not: `docs/DRY_RUN_GRID.md` "Offline
comparison".

Replay `receipt-flow-v1` uses collector receipt order, L2-derived BBOs and the
grid's pause/restart actions on a virtual clock. Use explicit scored bounds,
aligned `--inventory-unit` values and a historical `--initial-state` when one
exists. Otherwise disclose the flat start and missing warm state. Compare grid
interval deltas after **2026-09-12 20:26:31 UTC** (`causal-v5` deployment), never
its lifetime profit against a replay subinterval. Latencies remain configured;
collector gaps cannot reconstruct every grid process or network interruption.
