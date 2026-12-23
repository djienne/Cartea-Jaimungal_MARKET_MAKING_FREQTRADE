#!/usr/bin/env python3
"""Archive each period of the CASHCAT grid before the recordings expire.

WHY THIS EXISTS. The shared Hyperliquid recordings (HYPERLIQUID_DATA/data/hub)
are kept 90 days. A replay can only score a window while its shards exist, and
the grid's own event logs rotate at ~34 days, so once a period expires neither
can ever be produced again.

Every `--cadence-days` this writes a period directory holding a replay of every
grid variant plus the grid's P&L curve, small enough to commit. Both cover the
same span: from the previous archive's date to this one's. A failed replay
leaves `replay_FAILED.log`; every later run retries it while the recordings
exist, and the exit code stays 1 until it succeeds.

The replay runs in a throwaway container from the grid's own image, so it scores
with exactly the program that trades and needs no toolchain on the host.

Usage:
    python scripts/archive_period.py --dry-run     # what would be written
    python scripts/archive_period.py               # retry failures, archive if due
    python scripts/archive_period.py --force       # archive regardless

The cadence is the Windows task "MM CASHCAT period archive", daily at 04:30;
this script decides for itself whether a period is due, so most runs no-op.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parent
ROOT = SCRIPTS.parent

# The image the grid runs (docker-compose.yml): one simulator for both.
IMAGE = "mm-live:grid-receipt-flow-v1"
HUB = ROOT.parent / "HYPERLIQUID_DATA" / "data" / "hub"
DAY_MS = 86_400_000

# A period holds a leaderboard, ~22 session reports and a thinned P&L curve.
# The 2026-08-30 archive was 0.2 MB; 50 MB is generous headroom and still far
# below anything that hurts a clone.
SIZE_BUDGET_BYTES = 50 * 1024 * 1024

CONFIGS = ROOT / "rust_live" / "config"


def symbols():
    """Instruments with both a dry-run config and a grid spec to replay."""
    names = (path.stem.removeprefix("grid_") for path in sorted(CONFIGS.glob("grid_*.toml")))
    return [n.upper() for n in names if (CONFIGS / (n + "_dryrun_realistic.toml")).exists()]


def log(message):
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    print(stamp + " " + message, flush=True)


def utc(ms):
    return dt.datetime.fromtimestamp(ms / 1000, dt.timezone.utc).strftime("%Y-%m-%d %H:%M")


def midnight_ms(day):
    stamp = dt.datetime.strptime(day, "%Y-%m-%d").replace(tzinfo=dt.timezone.utc)
    return int(stamp.timestamp() * 1000)


def scoring_start(data_dir, symbol, since_ms):
    """`since_ms`, moved up so a whole recorded day precedes it; None without any.

    That day only fits the model and sizes the orders, as the grid does from
    live data at startup; it is not scored. A day whose recording starts late
    does not count: its volume, taken for a full day's, sizes the flow guard's
    buckets so small that the guard never lets go.
    """
    trades = Path(data_dir) / "events" / symbol / "trades"
    first = next((p.parent.name for p in sorted(trades.glob("????-??-??/00"))), None)
    return max(since_ms, midnight_ms(first) + DAY_MS) if first else None


# --------------------------------------------------------------------------
# Due-ness, taken from disk rather than from a timer
# --------------------------------------------------------------------------


def periods(out_dir, symbol):
    """[(directory, start of its date in ms)], oldest first."""
    found = []
    for path in sorted(Path(out_dir).glob("*_" + symbol)):
        try:
            found.append((path, midnight_ms(path.name.split("_")[0])))
        except ValueError:
            continue
    return found


def is_due(out_dir, symbol, cadence_days, now):
    """Whether `symbol` is due, and the reason either way.

    Deliberately derived from what is on disk, never from a sleep timer. A timer
    restarts its countdown on every reboot, and on a machine that reboots for
    Windows updates it can plausibly never fire -- the same class of failure
    that cost this project a 46 h grid run and a 19.65 h feed blackout.
    """
    known = periods(out_dir, symbol)
    if not known:
        return True, "no previous archive; establishing the baseline"
    previous = known[-1]
    age = now.timestamp() / 86_400 - previous[1] / DAY_MS
    if age >= cadence_days:
        return True, "last archive %s is %.1f d old" % (previous[0].name, age)
    return False, "last archive %s is %.1f d old, due at %.0f d" % (
        previous[0].name, age, cadence_days,
    )


# --------------------------------------------------------------------------
# The grid's curve
# --------------------------------------------------------------------------


def grid_history_paths(grid_dir):
    """Legacy root history plus every immutable run history, oldest first."""
    grid_dir = Path(grid_dir)
    paths = []
    legacy = grid_dir / "equity_history.csv"
    if legacy.is_file():
        paths.append(legacy)
    paths.extend(sorted((grid_dir / "runs").glob("*/equity_history.csv")))
    return paths


def slice_and_downsample(histories, target, since_ms, minutes):
    """Write the period's equity histories, thinned to `minutes`.

    Current runs live under ``runs/<run-id>``; the legacy root file is included
    when present. Independent ``run_started_ms`` values remain separate so a
    reset is never spliced into a continuous-looking curve.
    """
    import pandas as pd

    if isinstance(histories, (str, os.PathLike, Path)):
        histories = [histories]
    frames = [pd.read_csv(path) for path in histories]
    if not frames:
        return {"rows": 0, "rows_in_file": 0}
    frame = pd.concat(frames, ignore_index=True).drop_duplicates()
    total = len(frame)
    frame = frame[frame["ts_ms"] >= since_ms]
    if frame.empty:
        return {"rows": 0, "rows_in_file": total}
    bucket = int(minutes * 60_000)
    frame = frame.assign(_bucket=frame["ts_ms"] // bucket)
    groups = ["variant", "_bucket"]
    if "run_started_ms" in frame.columns:
        groups.insert(0, "run_started_ms")
    thinned = frame.groupby(groups, as_index=False).last()
    thinned = thinned.drop(columns="_bucket").sort_values("ts_ms")
    Path(target).parent.mkdir(parents=True, exist_ok=True)
    thinned.to_csv(target, index=False)
    return {
        "rows": int(len(thinned)),
        "rows_before_thinning": int(len(frame)),
        "rows_in_file": total,
        "resolution_minutes": minutes,
        "first_ts_ms": int(thinned["ts_ms"].iloc[0]),
        "last_ts_ms": int(thinned["ts_ms"].iloc[-1]),
    }


def compress(path):
    """zstd the file, replacing it, and return the compressed path."""
    import zstandard

    path = Path(path)
    target = path.with_suffix(path.suffix + ".zst")
    compressor = zstandard.ZstdCompressor(level=10)
    with path.open("rb") as src, target.open("wb") as dst:
        compressor.copy_stream(src, dst)
    path.unlink()
    return target


# --------------------------------------------------------------------------
# Subprocess
# --------------------------------------------------------------------------


def run(command, label):
    printable = " ".join(str(c) for c in command)
    log("  $ " + printable)
    done = subprocess.run(
        [str(c) for c in command], capture_output=True, text=True, cwd=str(ROOT)
    )
    tail = (done.stdout or "")[-4000:] + (done.stderr or "")[-4000:]
    if done.returncode != 0:
        log("  %s exited %d" % (label, done.returncode))
    return done.returncode, tail


def replay(period_dir, symbol, start_ms, until_ms, data_dir):
    """Score every grid variant over the period; keep the log if it fails.

    The container has its own run directory, so it cannot touch the grid's
    state. Only the JSON board and reports are kept, so no event logs.
    """
    name = symbol.lower()
    score = (
        "mm-live --config /opt/mm/config/%s_dryrun_realistic.toml replay"
        " --grid /opt/mm/config/grid_%s.toml --all-variants --no-event-log"
        " --from %d --scoring-from %d --to %d"
        " --board /tmp/replay_leaderboard.json --report /tmp/replay"
        " && cp /tmp/replay*.json /out/"
        % (name, name, start_ms - DAY_MS, start_ms, until_ms)
    )
    code, tail = run(
        [
            "docker", "run", "--rm", "--name", "mm-archive-replay", "--cpus", "1", "--memory", "16g",
            "--no-healthcheck",  # the image's probe reads the running grid's leaderboard
            "-v", "%s:/opt/mm/config:ro" % CONFIGS,
            "-v", "%s:/opt/scripts/HL_data:ro" % Path(data_dir).resolve(),
            "-v", "%s:/out" % Path(period_dir).resolve(),
            "--entrypoint", "sh", IMAGE, "-c", score,
        ],
        "replay",
    )
    failure = Path(period_dir) / "replay_FAILED.log"
    if code == 0:
        failure.unlink(missing_ok=True)
    else:
        failure.write_text(tail, encoding="utf-8")
        log("  replay failed; keeping the period with its failure log")
    return code == 0


# --------------------------------------------------------------------------
# The period README
# --------------------------------------------------------------------------


def replay_headline(board_json):
    """The replay board, rendered the same way the live one is.

    Both boards are the same schema on purpose -- a replay row and a live row
    come from the same `PaperVariant::leaderboard_row` -- so this reuses
    `leaderboard_headline` and only adds what is specific to a replay: the
    window it scored and the latency it assumed.
    """
    try:
        board = json.loads(Path(board_json).read_text(encoding="utf-8"))
    except Exception as error:  # noqa: BLE001 - a bad artifact must not kill the archive
        return ["- replay board unreadable: %r" % (error,)]
    window = board.get("replay")
    if not window:
        return ["- **this is not a replay board**; refusing to present it as one"]
    return [
        "- scored: %s -> %s UTC at %s ms assumed latency"
        % (
            utc(window["scoring_start_ms"]),
            utc(window["scoring_end_ms"]),
            window.get("latency_ms", "?"),
        ),
        "- prefix: first %.1f%% sizes orders and fits recalibrated rows; frozen profiles bypass fitting"
        % (100.0 * float(window.get("train_fraction", 0.0)),),
        "- Frozen-profile results before their original fitting/selection dates are in-sample; overlapping archives are not independent holdouts.",
    ] + leaderboard_headline(board_json)[2:]


def leaderboard_headline(path):
    try:
        board = json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception as error:  # noqa: BLE001
        return ["- leaderboard unreadable: %r" % (error,)]
    health = board.get("feed_health") or {}
    lines = [
        "- elapsed: %.1f h, %d resume(s)"
        % (board.get("elapsed_seconds", 0) / 3600.0, board.get("resumes", 0)),
        "- feed: %.2f%% down, event loss %s"
        % (health.get("downtime_fraction", 0.0) * 100.0, "YES" if health.get("event_loss") else "no"),
    ]
    # Rank here instead of trusting file order. Boards written before
    # 2026-09-10 lead with the best *promotable* row rather than the best row,
    # and promotability is false for every flatten variant, so `rows[:3]` on
    # one of those headlines the period with `baseline` at -193.50 while
    # `sweep1_flat300` sits at +953.05 further down. Nothing selects on
    # promotability any more, and these archives outlive the tape they score.
    rows = sorted(
        board.get("rows") or [],
        key=lambda row: (
            row.get("promotion_pnl_usdc") is None,
            -(row.get("promotion_pnl_usdc") or 0.0),
            str(row.get("name", "")).lower(),
        ),
    )
    if rows:
        lines += ["", "Exit values are hypothetical closes. Invalid rows retain stopped marks, not executed liquidation proceeds.", "", "| variant | net P&L | fills | inventory |", "| --- | ---: | ---: | ---: |"]
        shown = rows[:3] + ([None] if len(rows) > 6 else []) + rows[-3:] if len(rows) > 6 else rows
        for row in shown:
            if row is None:
                lines.append("| ... | | | |")
                continue
            lines.append(
                "| %s | %+.2f | %s | %s |"
                % (row["name"], row["net_pnl_usdc"], row["fills"], row["inventory_units"])
            )
    return lines


def write_readme(period_dir, symbol, since_ms, until_ms):
    """Describe a period from the files in it, so a retried one reads the same."""
    period_dir = Path(period_dir)
    board = period_dir / "replay_leaderboard.json"
    ranking = period_dir / "grid_leaderboard.json"
    body = [
        "# %s - period archived %s" % (symbol, period_dir.name.split("_")[0]),
        "",
        "Written by `scripts/archive_period.py` because the recordings behind it expire",
        "after 90 days: from then on these files are the only record of the period.",
        "",
        "- period: %s -> %s UTC" % (utc(since_ms), utc(until_ms)),
        "",
        "## Replay",
        "",
        "The variants the grid runs, scored offline by the same simulator. Rows are not",
        "the same measurement as the grid table below: the replay starts flat and is one",
        "continuous pass over this period at an assumed latency, while a grid row is the",
        "running total of the whole run and may be stitched across restarts. See",
        "`docs/DRY_RUN_GRID.md` for the fidelity limits.",
        "",
    ]
    body += (
        replay_headline(board) if board.exists()
        else ["- **the replay failed**; see `replay_FAILED.log`"]
    )
    body += ["", "## Dry-run grid", ""]
    body += leaderboard_headline(ranking) if ranking.exists() else ["- no grid run found"]
    body += [
        "",
        "## Files",
        "",
        "| file | what it is |",
        "| --- | --- |",
        "| `replay_leaderboard.json` | every grid variant, replayed over the period |",
        "| `replay-<variant>.json` | that variant's full session report, with the program build |",
        "| `grid_leaderboard.json` | the grid's ranking at the moment of archiving |",
        "| `grid_equity_curve.csv.zst` | the period's P&L curve, thinned and compressed |",
        "| `grid_pnl_curve.png` | that curve, rendered |",
        "",
    ]
    (period_dir / "README.md").write_text("\n".join(body) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------
# One archive
# --------------------------------------------------------------------------


def archive(symbol, args, now):
    """Write the period since the last archive. True when its replay succeeded."""
    known = periods(args.out, symbol)
    today = now.strftime("%Y-%m-%d")
    final_dir = Path(args.out) / ("%s_%s" % (today, symbol))
    since_ms = max((start for path, start in known if path != final_dir), default=0)
    until_ms = midnight_ms(today)
    start_ms = scoring_start(args.data_dir, symbol, since_ms)
    if start_ms is None or start_ms >= until_ms:
        log("  %s: no recordings for this period under %s" % (symbol, args.data_dir))
        return False
    log("  %s: %s -> %s UTC -> %s" % (symbol, utc(start_ms), utc(until_ms), final_dir.name))
    if args.dry_run:
        log("  --dry-run: stopping before the replay")
        return True

    # Build in `.partial` and rename at the end, so a period directory only ever
    # exists complete. The replay takes many minutes and the artifacts land one
    # at a time; without this, a `git add docs/history` mid-run would commit a
    # half-written period, and `last_period` would count it as done and skip the
    # next cycle. `.partial` is gitignored for the same reason.
    period_dir = final_dir.with_name(final_dir.name + ".partial")
    if period_dir.exists():
        shutil.rmtree(period_dir)
    period_dir.mkdir(parents=True, exist_ok=True)

    # 1. The replay.
    replayed = replay(period_dir, symbol, start_ms, until_ms, args.data_dir)

    # 2. The grid: leaderboard, the period's slice of the curve, and the render.
    leaderboard = Path(args.grid_dir) / "leaderboard.json"
    if leaderboard.exists():
        shutil.copy2(leaderboard, period_dir / "grid_leaderboard.json")

    histories = grid_history_paths(args.grid_dir)
    if histories:
        sliced = period_dir / "grid_equity_curve.csv"
        stats = slice_and_downsample(histories, sliced, since_ms, args.resolution_minutes)
        if stats["rows"]:
            run(
                [
                    sys.executable,
                    SCRIPTS / "grid_pnl_curve.py",
                    "--history", sliced,
                    "--out", period_dir / "grid_pnl_curve.png",
                ],
                "grid_pnl_curve.py",
            )
            packed = compress(sliced)
            log("  curve: %d rows -> %.0f KB" % (stats["rows"], packed.stat().st_size / 1024))
        else:
            sliced.unlink(missing_ok=True)
            log("  curve: no grid samples inside this period")

    write_readme(period_dir, symbol, start_ms, until_ms)
    size = sum(f.stat().st_size for f in period_dir.rglob("*") if f.is_file())
    # The rename is what publishes the period: until now nothing outside
    # `.partial` existed, so there was never a half-written archive to commit or
    # to mistake for a finished one.
    if final_dir.exists():
        shutil.rmtree(final_dir)
    period_dir.rename(final_dir)
    log("  wrote %s: %.0f KB" % (final_dir.name, size / 1024))
    # These are committed, so a period that quietly grows by three orders of
    # magnitude is a defect in whatever wrote it, not something to discover in
    # `git push`. The archive is kept either way -- evidence beats tidiness --
    # but it says so loudly enough that nobody commits 1.6 GB by accident.
    if size > SIZE_BUDGET_BYTES:
        biggest = sorted(
            ((sum(f.stat().st_size for f in e.rglob("*")) if e.is_dir() else e.stat().st_size, e.name)
             for e in final_dir.iterdir()),
            reverse=True,
        )[:3]
        log("  WARNING %s is %.0f MB, over the %.0f MB budget for a committed period"
            % (final_dir.name, size / 1e6, SIZE_BUDGET_BYTES / 1e6))
        for entry_size, name in biggest:
            log("    %-32s %.0f MB" % (name, entry_size / 1e6))
        log("    do not commit this until it is understood")
    return replayed


def retry_failed(symbol, args):
    """Replay again each period whose replay failed. True when none is left."""
    known = periods(args.out, symbol)
    done = True
    for (_, since_ms), (period_dir, until_ms) in zip(known, known[1:]):
        if not (period_dir / "replay_FAILED.log").exists():
            continue
        start_ms = scoring_start(args.data_dir, symbol, since_ms)
        if start_ms is None or start_ms >= until_ms:
            log("  %s: replay missing and its recordings have expired" % period_dir.name)
            continue
        log("  %s: replay missing, scoring %s -> %s UTC" % (period_dir.name, utc(start_ms), utc(until_ms)))
        if args.dry_run or not replay(period_dir, symbol, start_ms, until_ms, args.data_dir):
            done = False
            continue
        write_readme(period_dir, symbol, start_ms, until_ms)
    return done


def uncommitted(out_dir):
    """How many period directories Git reports uncommitted, or -1.

    This script writes but never commits, so every run says what is waiting.
    """
    try:
        # --no-optional-locks: only reads, so never contend with a git in use.
        result = subprocess.run(
            ["git", "--no-optional-locks", "status", "--porcelain", "--", str(out_dir)],
            capture_output=True, text=True, cwd=str(ROOT), timeout=30,
        )
    except Exception:  # noqa: BLE001
        return -1
    if result.returncode != 0:
        return -1
    periods = set()
    for line in result.stdout.splitlines():
        parts = line[3:].strip().strip('"').split("/")
        if len(parts) > 2:
            periods.add(parts[2])
    return len(periods)


def cycle(args):
    now = dt.datetime.now(dt.timezone.utc)
    Path(args.out).mkdir(parents=True, exist_ok=True)
    complete = True
    for symbol in symbols():
        # Oldest first: those recordings expire first.
        complete &= retry_failed(symbol, args)
        due, why = is_due(args.out, symbol, args.cadence_days, now)
        log("  %s: %s - %s" % (symbol, "DUE" if (due or args.force) else "not due", why))
        if due or args.force:
            complete &= archive(symbol, args, now)
    pending = uncommitted(args.out)
    if pending > 0:
        log("%d history path(s) uncommitted - inspect `git status` before committing" % pending)
    elif pending == 0:
        log("all periods committed")
    return complete


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--data-dir", type=Path, default=HUB)
    parser.add_argument(
        "--grid-dir", type=Path, default=ROOT / "rust_live" / "reports" / "grid_live"
    )
    parser.add_argument("--out", type=Path, default=ROOT / "docs" / "history")
    parser.add_argument(
        "--cadence-days", type=float, default=21.0,
        help="days between archives; the recordings are kept 90",
    )
    parser.add_argument(
        "--resolution-minutes", type=float, default=15.0,
        help="equity curve thinning; 60 s full resolution is ~95 MB/month",
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="report what would happen, write nothing"
    )
    parser.add_argument("--force", action="store_true", help="archive even when not due")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    log("archiver: cadence %.0f d, out %s" % (args.cadence_days, args.out))
    return 0 if cycle(args) else 1


if __name__ == "__main__":
    raise SystemExit(main())
