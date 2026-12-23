# Toxic-flow guard

## The problem it addresses

The 161.95 h staged sweep put the entire loss in one six-hour window. 26 of the
other 27 sum to **+35.28 USDC**; `08-22 03:57` alone is **−241.17** on 1,771
fills. Looking at what that window actually was changes the problem, because it
is not a slow toxic drift — it is a liquidation cascade:

```
05:11:00  mid 0.12305     —
05:11:15  mid 0.11453   −8%
05:11:20  mid 0.09952  −31%     ← ten seconds
05:11:30  mid 0.08414  −45%
05:12:00  mid 0.03900  −70%     ← sixty seconds
05:16:00  mid ~0.11            recovered
```

This guard does not predict the cascade. Its narrower goal is to stop adding
exposure once the move is observable and to stay out of the aftermath.

## Why the existing toxicity gate did not help

There is already a toxicity metric — `toxicity = κ·ε` per side, gated by
`calibration.max_toxicity = 1.5` (`rust_live/crates/cj-data/src/calibration.rs`). Through
this cascade the sweep's own diagnostics record **0.254 / 0.235**, six times
below the threshold. It is a slowly-varying property of the calibration fit, not
a flow alarm, and it never fires here. It is left alone; this guard is separate.

## Two tiers, measured

Both thresholds were chosen on the full 6.8-day tape, and both have **zero false
positives outside the cascade**:

| tier | fires | outside crash | first trip | mid had moved |
|---|---:|---:|---|---:|
| mid move ≥ 8% in 5 s | 72 | **0** | 05:11:15 | **−14%** |
| VPIN ≥ 0.40 | 64 buckets | **0** | 05:11:31 | −45% |

They are kept together because they do different jobs. The breaker is 16 seconds
and 31 percentage points earlier, so it bounds the damage. VPIN is slower but
identifies the *regime* — 86% of the losing window's volume arrived after it
fired — so it is what prevents re-entering the aftermath.

At 8% the breaker was the tightest threshold with no false positives on the
selection tape; 5% produced four. Re-verification over 165.11 h still found zero
outside-cascade breaches, with maximum outside VPIN 0.371 (up from 0.362) and
cascade peak 0.663.

### Why not VPIN's own CDF

The reference implementation (`VPIN_PYTHON_CRYPTO`) ranks VPIN as a rolling
percentile and alerts above 0.99. That was tried and rejected: on a 2-day
lookback the CDF reaches 1.00 in **four benign windows**, because the tape is far
shorter than the 90 days that percentile assumes. Raw VPIN with an absolute
threshold separates cleanly here, so that is what ships.

One input is better than the reference's: it infers buy volume from Binance's
taker-buy aggregate on 1-minute klines, whereas every `TradePrint` here carries
the aggressor side, so the buy/sell split is exact rather than reconstructed.

## Behaviour

- **Trip** on either tier. Quotes go empty, which cancels resting orders
  immediately — a `None` target bypasses the requote hold window by design.
- **Re-entry needs both** VPIN back under threshold *and* `cooldown_ms` elapsed.
  VPIN alone can dip mid-cascade as a bucket completes; a timer alone would
  re-enter a live one. A fresh breach re-arms the clock, so a cascade cannot
  expire its own cooldown. On this event VPIN cleared ~16 minutes after the
  trip, about when price stabilised — the two conditions agreed.
- **Bucket size.** In the paper grid and the replay (since 2026-12-23) a bucket is
  the last 24 h of volume / `vpin_buckets_per_day`, measured again every hour, and
  the kept trades are counted again at the new size. Both start from recorded
  trades, so there is no warm-up and a restart changes nothing. Live still sizes
  its buckets once, from the 2 h calibration window at startup. The grid did the
  same before, and on the CASHCAT recordings from October to December that made
  the guard a matter of luck: depending on the start time it withheld quotes 0%
  to 91% of the following week.
- While VPIN is still warming up it reads `None`, which is treated as neither
  safe nor toxic: only the fast breaker is armed. A tripped guard does not
  re-open on the ordinary rule (it has no statistic to clear on). Warm-up lasts
  `vpin_window_buckets` buckets of `daily volume / vpin_buckets_per_day` —
  about 14 h after a restart at the defaults — and until 2026-09-02 a trip in
  that window stayed closed for the rest of it, inventory included. Warm-up
  re-entry is now its own rule: `warmup_reentry_cooldown_ms` (2x the ordinary
  cooldown) must have elapsed *and* the trailing mid move must be under
  `warmup_reentry_calm_fraction` x `fast_move_threshold_bps`. That is still
  not a bare timer — the breaker's own window has to be calm at a stricter
  line than the trip line, and a fresh breach re-arms the clock — but it is a
  bounded acceptance of a second-leg risk against a multi-hour blackout.
- `reduce_only_while_tripped` (default off) publishes the inventory-reducing
  side as a reduce-only quote while tripped instead of withdrawing entirely.
  It is a strategy change, not a bug fix: it puts maker orders into exactly
  the regime the guard withdraws from, and the guard's evidence base is one
  cascade. It needs its own replay study against the 2026-08-22 window before
  it is switched on.
- It is a *quoting* gate, not a flattening action: it cancels resting orders but
  does not immediately close inventory. That limitation is why an earlier alarm
  can still perform worse when it freezes a directional position; see
  `FLOW_GUARD_CANDIDATES.md`.

Withdrawals are attributed to `QuoteReason::ToxicFlow`, so every report and JSONL
line says why, and trip counts are visible in the dry-run logs.

## Re-run of 2026-09-02: schema v5, current simulator, `reduce_only_while_tripped`

Re-run on the same frozen tapes after two changes that both move the numbers:
schema v5 (`lambda_raw x survival intercept`), and a loader that carries all
twenty recorded book levels instead of the top one. The second matters more:
under the current queue model (`DRY_RUN_GRID.md`) a quote resting inside a
one-level book could never fill, so fill counts drop sharply here and are not
comparable with the table further down.

| 16 h window, current simulator | guard off | guard on | guard on + reduce-only |
|---|---:|---:|---:|
| **crash** 08-21 20:00 → 08-22 12:00 | −6.67 (10 fills, ends flat) | **+0.10** (6 fills, ends flat) | +0.10 (bit-identical) |
| **calm** 08-19 08:00 → 08-20 00:00 | −58.67 (244 fills, +1,095) | −58.67 (bit-identical) | −58.67 (bit-identical) |

Direction and mechanism hold: the guard still removes the cascade loss on the
crash tape (`risk_limit` withdrawals 7,902 → 311) and never fires on the calm
control.

`reduce_only_while_tripped` is **inert on this evidence**. It is bit-identical
to guard-on on both tapes because the guard tripped while the book was flat: at
the current fill rate there was no inventory to reduce when the breaker fired.
The lever therefore stays off. The experiment that would decide it — a trip
while holding a position — needs either a tape where a fill precedes the
cascade closely enough, or a fill model that can see queues deeper than the
twenty recorded levels (most of this strategy's quotes rest beyond them, which
is why `unknown_queue_activations` is ~38,000 per leg). Neither exists today.

Provenance: `scripts/guard_study/configs/{crash,calm}_guard{off,on}_v5.toml` and
`*_guardon_ro.toml`; run artifacts under `scripts/guard_study_tapes/runs/<name>/`
(git-ignored).

## The A/B

Replayed over frozen shard sets (the collector keeps writing, so an unfrozen
tape would score different data on each leg). Same binary, same config, one
field changed.

| 16 h window | guard off | guard on | effect |
|---|---:|---:|---:|
| **crash** 08-21 20:00 → 08-22 12:00 | −87.95 | **−23.13** | **+64.82** |
| **calm** 08-19 08:00 → 08-20 00:00 | −80.90 | −80.90 | **0.00** |

*(Re-baselined by `FLOW_GUARD_CANDIDATES.md`, which records why the guard-on leg
moved from the originally published −33.88. Direction and mechanism unchanged.)*

In the crash window the loss falls by 74%, and the mechanism is visible in the
detail rather than only the total:

| | off | on |
|---|---:|---:|
| ending inventory | 2,091 | **74** |
| 5 s markout | −166.48 | **−29.40** |
| `risk_limit` withdrawals | 83,792 | 311 |
| fills | 389 | 274 |

It stopped the cascade accumulation, which is what the −241 was made of. The
`risk_limit` collapse is the same fact seen from the other side: the guard
prevented the losses that were tripping the daily-loss limit.

In the calm control it is **bit-identical** — same 1,208 fills, same ending
inventory, same P&L. It never fired in 16 hours of normal trading.

### A first attempt that measured nothing

The first A/B returned *identical* P&L with the guard on and off despite 31,499
trips: `risk_limit 432,753` off versus `risk_limit 401,254 + toxic_flow 31,499`
on, the same total. A daily-loss limit had latched on day one, so the guard only
relabelled a withdrawal that was already happening. Scope the window so the
strategy starts unlatched, or the test measures nothing.

## Limits, stated plainly

- **n = 1.** One cascade in 6.8 days. The thresholds were chosen on the single
  event they are then tested against, so the zero-false-positive claim is only as
  good as that window. Re-check as the tape grows toward its retention limit.
  *Re-checked on 165.11 h with still zero false positives, though the VPIN
  headroom is narrowing: `FLOW_GUARD_CANDIDATES.md`.*
- **It cannot prevent the first fills.** At −14% the resting bids have already
  been hit. This bounds the damage; it does not avoid it.
- **A guard is not an edge.** Both A/B legs still lose money. If CASHCAT's
  economics only work once a 70% cascade is excluded, that is a finding about the
  instrument, not a fixed strategy.

- **0.40 now blocks much of the time, and still beat every higher limit**
  (2026-12-23). CASHCAT's trading thinned out: VPIN's median is 0.33 to 0.50, so
  0.40 withholds quotes 22% to 65% of a period. Net P&L in USDC, summed over eight
  strategies replayed at each limit:

  | scored | 0.40 | 0.45 | 0.50 | 0.55 | 0.60 | 0.70 | off |
  |---|---:|---:|---:|---:|---:|---:|---:|
  | 2026-08-22 (cascade) | -70 | -66 | -77 | -72 | -67 | -71 | -426 |
  | 10-03 to 10-22 | -137 | -212 | -175 | -122 | -133 | -126 | -126 |
  | 10-22 to 11-12 | -70 | -66 | -149 | -72 | -74 | -73 | -73 |
  | 11-12 to 12-03 | -96 | -277 | -352 | -398 | -408 | -407 | -413 |
  | 12-03 to 12-23 | 286 | 366 | 406 | 387 | 484 | 467 | 418 |

  Chosen on the first two periods, 0.55 leads 0.40 by 13 USDC; on the last two it
  trails by 201. No limit is reliably better, so 0.40 stays. In the cascade the
  fast breaker did the work: the limit made no difference, no guard cost six times
  as much.

## Configuration

`[flow_guard]` in the config, and a lever in the dry-run grid
(`flow_guard_enabled`, `vpin_threshold`, `fast_move_threshold_bps`) so guarded
and unguarded variants can quote the same live feed side by side — the honest
out-of-sample test that the replay A/B above cannot be.
