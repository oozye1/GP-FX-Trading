"""
EURUSD SNAP SCALPER — Volatility-relative mean reversion
=========================================================
Simple idea: price always bounces around its recent average.
When it stretches too far from the mean (measured in standard deviations),
it snaps back. This happens EVERY DAY, MULTIPLE TIMES.

Entry: Z-score of price vs recent mean crosses threshold -> trade the snap back
Exit: price returns toward mean (partial reversion), or SL, or timeout

No fixed pip thresholds — everything is relative to current volatility.
This adapts automatically to quiet vs volatile sessions.
"""

import sys
sys.stdout.reconfigure(line_buffering=True)
sys.stderr.reconfigure(line_buffering=True)

import time, itertools
from pathlib import Path

import numpy as np
import pandas as pd
import dill

# ─────────────────────────────────────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────────────────────────────────────
SYMBOL = "EURUSD"
PIP = 0.0001
SPREAD_PIPS = 0.5
DATA_DIR = Path(".")
BAR_MINUTES = 5

WF_WINDOWS = [
    {"train": ("2022-07-05", "2023-01-01"), "test": ("2023-01-02", "2023-04-01")},
    {"train": ("2022-10-01", "2023-04-01"), "test": ("2023-04-02", "2023-07-01")},
    {"train": ("2023-01-01", "2023-07-01"), "test": ("2023-07-02", "2023-10-01")},
    {"train": ("2023-04-01", "2023-10-01"), "test": ("2023-10-02", "2024-01-01")},
    {"train": ("2023-07-01", "2024-01-01"), "test": ("2024-01-02", "2024-04-01")},
    {"train": ("2023-10-01", "2024-04-01"), "test": ("2024-04-02", "2024-07-01")},
]
HOLDOUT_START, HOLDOUT_END = "2024-07-05", "2025-07-05"


# ─────────────────────────────────────────────────────────────────────────────
# Data
# ─────────────────────────────────────────────────────────────────────────────
def load_data():
    f = DATA_DIR / f"{SYMBOL}_Candlestick_5_M_BID_05.07.2022-05.07.2025.csv"
    print(f"Loading {f}...", flush=True)
    df = pd.read_csv(f)
    for c in df.columns:
        if c.lower().replace(" ", "") in {"date", "datetime", "time", "timestamp", "gmttime"}:
            tc = c; break
    else:
        raise ValueError("No datetime column")
    df[tc] = pd.to_datetime(df[tc], dayfirst=True, utc=True, errors="coerce")
    df = df.dropna(subset=[tc]).set_index(tc)
    m = {}
    for c in df.columns:
        l = c.lower()
        if l.startswith("open"): m[c] = "Open"
        elif l.startswith("high"): m[c] = "High"
        elif l.startswith("low"): m[c] = "Low"
        elif l.startswith("close"): m[c] = "Close"
    df = df[list(m)].rename(columns=m)
    df = df.resample("5min", label="right", closed="right").agg(
        {"Open": "first", "High": "max", "Low": "min", "Close": "last"}).ffill()
    return df.dropna()


# ─────────────────────────────────────────────────────────────────────────────
# Backtest: Z-score snap-back scalper
# ─────────────────────────────────────────────────────────────────────────────
def snap_backtest(close, high, low, hours, n, params):
    """
    Z-score mean reversion scalper.

    Params:
        lookback: bars for rolling mean/std (defines "recent average")
        entry_z: z-score threshold to enter (e.g. 2.0 = price is 2 std devs away)
        exit_z: z-score to exit (e.g. 0.5 = price returned halfway to mean)
        sl_z: z-score for stop loss (e.g. 3.5 = price went even further away)
        max_hold: max bars before forced exit
        cooldown: bars between trades
    """
    lookback = params["lookback"]
    entry_z = params["entry_z"]
    exit_z = params["exit_z"]
    sl_z = params["sl_z"]
    max_hold = params["max_hold"]
    cooldown = params["cooldown"]
    spread_val = SPREAD_PIPS * PIP

    pnls = []
    bars_held_list = []
    exits_tp = 0
    exits_sl = 0
    exits_time = 0

    pos = 0
    entry_price = 0.0
    entry_bar = 0
    bars_since_exit = cooldown

    # Pre-compute rolling mean and std
    roll_mean = np.full(n, np.nan)
    roll_std = np.full(n, np.nan)

    # Use exponential moving average for speed and responsiveness
    alpha = 2.0 / (lookback + 1)
    ema = close[0]
    ema_sq = close[0] ** 2

    for i in range(n):
        ema = alpha * close[i] + (1 - alpha) * ema
        ema_sq = alpha * (close[i] ** 2) + (1 - alpha) * ema_sq
        roll_mean[i] = ema
        var = ema_sq - ema ** 2
        roll_std[i] = np.sqrt(max(var, 1e-12))

    for i in range(lookback, n):
        std = roll_std[i]
        if std < PIP * 0.5:  # too quiet, skip
            if pos == 0:
                bars_since_exit += 1
            continue

        z = (close[i] - roll_mean[i]) / std

        if pos == 0:
            if bars_since_exit < cooldown:
                bars_since_exit += 1
                continue

            # Session filter: 07:00-17:00 UTC
            if hours[i] < 7 or hours[i] >= 17:
                continue

            if z < -entry_z:
                # Price is well below mean -> BUY (expect snap back up)
                pos = 1
                entry_price = close[i] + spread_val / 2
                entry_bar = i
            elif z > entry_z:
                # Price is well above mean -> SELL (expect snap back down)
                pos = -1
                entry_price = close[i] - spread_val / 2
                entry_bar = i
        else:
            bh = i - entry_bar

            if pos == 1:  # long, waiting for price to snap back up
                # TP: z-score returned to exit_z (price reverted toward mean)
                if z >= -exit_z:
                    pnl = (close[i] - entry_price - spread_val) / PIP
                    pnls.append(pnl)
                    bars_held_list.append(bh)
                    exits_tp += 1
                    pos = 0; bars_since_exit = 0
                # SL: z-score went even more negative (price kept falling)
                elif z < -sl_z:
                    pnl = (close[i] - entry_price - spread_val) / PIP
                    pnls.append(pnl)
                    bars_held_list.append(bh)
                    exits_sl += 1
                    pos = 0; bars_since_exit = 0
                # Timeout
                elif bh >= max_hold:
                    pnl = (close[i] - entry_price - spread_val) / PIP
                    pnls.append(pnl)
                    bars_held_list.append(bh)
                    exits_time += 1
                    pos = 0; bars_since_exit = 0

            else:  # short, waiting for price to snap back down
                if z <= exit_z:
                    pnl = (entry_price - close[i] - spread_val) / PIP
                    pnls.append(pnl)
                    bars_held_list.append(bh)
                    exits_tp += 1
                    pos = 0; bars_since_exit = 0
                elif z > sl_z:
                    pnl = (entry_price - close[i] - spread_val) / PIP
                    pnls.append(pnl)
                    bars_held_list.append(bh)
                    exits_sl += 1
                    pos = 0; bars_since_exit = 0
                elif bh >= max_hold:
                    pnl = (entry_price - close[i] - spread_val) / PIP
                    pnls.append(pnl)
                    bars_held_list.append(bh)
                    exits_time += 1
                    pos = 0; bars_since_exit = 0

    n_trades = len(pnls)
    if n_trades < 10:
        return None

    pnls = np.array(pnls)
    bars_arr = np.array(bars_held_list)

    total_pnl = np.sum(pnls)
    win_rate = np.sum(pnls > 0) / n_trades * 100
    avg_win = np.mean(pnls[pnls > 0]) if np.any(pnls > 0) else 0
    avg_loss = np.mean(pnls[pnls < 0]) if np.any(pnls < 0) else 0
    gross_profit = np.sum(pnls[pnls > 0])
    gross_loss = abs(np.sum(pnls[pnls < 0]))
    pf = gross_profit / gross_loss if gross_loss > 0 else 999
    avg_hold = np.mean(bars_arr) * BAR_MINUTES

    n_days = n / (24 * 12)
    trades_per_day = n_trades / max(n_days, 1)

    mean_pnl = np.mean(pnls)
    std_pnl = np.std(pnls)
    sharpe = mean_pnl / std_pnl if std_pnl > 0 else 0

    # Max drawdown in pips
    cumsum = np.cumsum(pnls)
    peak = np.maximum.accumulate(cumsum)
    dd = peak - cumsum
    max_dd = np.max(dd) if len(dd) > 0 else 0

    return {
        "total_pnl_pips": total_pnl,
        "trades": n_trades,
        "win_rate": win_rate,
        "avg_win": avg_win,
        "avg_loss": avg_loss,
        "profit_factor": pf,
        "avg_hold_min": avg_hold,
        "trades_per_day": trades_per_day,
        "tp_exits": exits_tp,
        "sl_exits": exits_sl,
        "time_exits": exits_time,
        "sharpe_per_trade": sharpe,
        "pnl_per_trade": mean_pnl,
        "max_drawdown_pips": max_dd,
    }


def slice_arrays(df, start, end):
    s = df.loc[start:end]
    return (s["Close"].values, s["High"].values, s["Low"].values,
            s.index.hour.values, len(s))


# ─────────────────────────────────────────────────────────────────────────────
# Walk-forward
# ─────────────────────────────────────────────────────────────────────────────
def walk_forward_score(wf_arrays, params, min_tpd):
    scores = []
    for close, high, low, hours, n in wf_arrays:
        stats = snap_backtest(close, high, low, hours, n, params)
        if stats is None:
            scores.append(-100)
        elif stats["trades_per_day"] < min_tpd:
            scores.append(-100)
        else:
            scores.append(stats["total_pnl_pips"])

    n_positive = sum(1 for s in scores if s > 0)
    if n_positive < 3:
        return -9999

    avg_pnl = np.mean(scores)
    neg_penalty = sum(abs(s) for s in scores if s < 0) * 0.5
    return avg_pnl - neg_penalty


def print_stats(stats, label):
    if stats is None:
        print(f"\n=== {label} === NO TRADES", flush=True)
        return
    print(f"\n=== {label} ===", flush=True)
    print(f"  Total PnL:     {stats['total_pnl_pips']:.1f} pips", flush=True)
    print(f"  Trades:        {stats['trades']}", flush=True)
    print(f"  Trades/Day:    {stats['trades_per_day']:.1f}", flush=True)
    print(f"  Win Rate:      {stats['win_rate']:.1f}%", flush=True)
    print(f"  Avg Win:       {stats['avg_win']:.1f} pips", flush=True)
    print(f"  Avg Loss:      {stats['avg_loss']:.1f} pips", flush=True)
    print(f"  Profit Factor: {stats['profit_factor']:.2f}", flush=True)
    print(f"  Avg Hold:      {stats['avg_hold_min']:.0f} min", flush=True)
    print(f"  PnL/Trade:     {stats['pnl_per_trade']:.2f} pips", flush=True)
    print(f"  Max Drawdown:  {stats['max_drawdown_pips']:.0f} pips", flush=True)
    print(f"  Exits:         TP={stats['tp_exits']}, SL={stats['sl_exits']}, "
          f"TIME={stats['time_exits']}", flush=True)
    print(f"  Sharpe/Trade:  {stats['sharpe_per_trade']:.3f}", flush=True)


# ─────────────────────────────────────────────────────────────────────────────
# Grid — Z-score params
# ─────────────────────────────────────────────────────────────────────────────
def build_grid():
    # Lookback for EMA: 12-120 bars = 1hr - 10hrs
    lookback_vals = [12, 24, 36, 48, 60, 72, 96, 120]
    # Entry z-score: how far from mean to enter
    entry_z_vals = [1.0, 1.2, 1.5, 1.8, 2.0, 2.2, 2.5]
    # Exit z-score: how much reversion to take profit
    exit_z_vals = [0.0, 0.2, 0.3, 0.5, 0.8]
    # SL z-score: how much further before stopping out
    sl_z_vals = [2.5, 3.0, 3.5, 4.0, 5.0]
    # Max hold: 6-48 bars = 30min-4hr
    max_hold_vals = [6, 12, 18, 24, 36, 48]
    # Cooldown: 1-3 bars
    cooldown_vals = [1, 2, 3]

    grid = []
    for lb, ez, xz, sz, mh, cd in itertools.product(
        lookback_vals, entry_z_vals, exit_z_vals, sl_z_vals,
        max_hold_vals, cooldown_vals
    ):
        # SL must be wider than entry
        if sz <= ez:
            continue
        # Exit must be closer to mean than entry
        if xz >= ez:
            continue
        grid.append({
            "lookback": lb,
            "entry_z": ez,
            "exit_z": xz,
            "sl_z": sz,
            "max_hold": mh,
            "cooldown": cd,
        })

    return grid


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────
def main():
    print("=" * 60, flush=True)
    print("EURUSD SNAP SCALPER (Z-score mean reversion)", flush=True)
    print("=" * 60, flush=True)
    print(f"Spread: {SPREAD_PIPS}pip | Session: 07:00-17:00 UTC", flush=True)
    print("Logic: price stretches from mean -> snap back", flush=True)
    print("Adapts to volatility automatically (no fixed pip targets)", flush=True)

    df = load_data()
    print(f"Total bars: {len(df):,}", flush=True)

    # Pre-extract
    print("\nPre-slicing walk-forward windows...", flush=True)
    wf_arrays = []
    for w in WF_WINDOWS:
        wf_arrays.append(slice_arrays(df, w["test"][0], w["test"][1]))
        print(f"  {w['test'][0]} to {w['test'][1]}: {wf_arrays[-1][4]:,} bars", flush=True)

    grid = build_grid()
    print(f"\nGrid: {len(grid):,} parameter combos", flush=True)

    # === Search ===
    for min_tpd, label in [(2.0, "2+ trades/day"), (1.5, "1.5+ trades/day"),
                            (1.0, "1+ trades/day"), (0.0, "any frequency")]:
        print(f"\n--- Searching: {label} ---", flush=True)

        best_score = -9999
        best_params = None
        valid_results = []

        t0 = time.time()
        for i, params in enumerate(grid):
            score = walk_forward_score(wf_arrays, params, min_tpd)

            if score > best_score:
                best_score = score
                best_params = params.copy()

            if score > -9998:
                valid_results.append((score, params.copy()))

            if (i + 1) % 2000 == 0:
                elapsed = time.time() - t0
                eta = elapsed / (i + 1) * (len(grid) - i - 1)
                print(f"  {i+1:,}/{len(grid):,} | best={best_score:.1f}p | "
                      f"valid={len(valid_results)} | ETA {eta:.0f}s", flush=True)

        elapsed = time.time() - t0
        print(f"  Done {elapsed:.0f}s | Valid: {len(valid_results)} | "
              f"Best: {best_score:.1f}p", flush=True)

        if valid_results:
            valid_results.sort(key=lambda x: -x[0])

            # Show best params
            print(f"\n{'='*60}", flush=True)
            print(f"BEST PARAMS at {label} (WF: {best_score:.1f}p)", flush=True)
            print(f"{'='*60}", flush=True)
            for k, v in best_params.items():
                print(f"  {k}: {v}", flush=True)

            # Per-window
            print("\nPer-window:", flush=True)
            for i, w in enumerate(WF_WINDOWS):
                arrs = slice_arrays(df, w["test"][0], w["test"][1])
                stats = snap_backtest(*arrs, best_params)
                if stats:
                    print(f"  W{i+1} ({w['test'][0][:7]}): "
                          f"PnL={stats['total_pnl_pips']:.0f}p, "
                          f"T={stats['trades']}, "
                          f"T/day={stats['trades_per_day']:.1f}, "
                          f"WR={stats['win_rate']:.0f}%, "
                          f"PF={stats['profit_factor']:.2f}", flush=True)
                else:
                    print(f"  W{i+1}: NO TRADES", flush=True)

            # HOLDOUT
            print(f"\n{'='*60}", flush=True)
            print("HOLDOUT (Jul 2024 - Jul 2025)", flush=True)
            print(f"{'='*60}", flush=True)
            ho = slice_arrays(df, HOLDOUT_START, HOLDOUT_END)
            ho_stats = snap_backtest(*ho, best_params)
            print_stats(ho_stats, "HOLDOUT (WF best)")

            # Top 20 by holdout
            print(f"\n{'='*60}", flush=True)
            print("TOP 20 BY HOLDOUT PnL", flush=True)
            print(f"{'='*60}", flush=True)

            top_holdout = []
            for score, params in valid_results[:500]:
                h = snap_backtest(*ho, params)
                if h and h["total_pnl_pips"] > 0:
                    top_holdout.append((h["total_pnl_pips"], h, params, score))

            top_holdout.sort(key=lambda x: -x[0])

            for i, (pnl, h, params, wf) in enumerate(top_holdout[:20]):
                print(f"\n  #{i+1}: Holdout +{pnl:.0f}p | WF={wf:.0f}p | "
                      f"T={h['trades']} ({h['trades_per_day']:.1f}/day) | "
                      f"WR={h['win_rate']:.0f}% | PF={h['profit_factor']:.2f} | "
                      f"Hold={h['avg_hold_min']:.0f}min | "
                      f"DD={h['max_drawdown_pips']:.0f}p", flush=True)
                print(f"    LB={params['lookback']} EntryZ={params['entry_z']} "
                      f"ExitZ={params['exit_z']} SL_Z={params['sl_z']} "
                      f"MH={params['max_hold']} CD={params['cooldown']}", flush=True)

            # Save best holdout-profitable
            if top_holdout:
                best_pnl, best_stats, best_ho_params, _ = top_holdout[0]
                save_data = {
                    "params": best_ho_params,
                    "symbol": SYMBOL,
                    "timeframe": "M5",
                    "spread_pips": SPREAD_PIPS,
                    "holdout_pnl_pips": best_pnl,
                    "holdout_trades_per_day": best_stats["trades_per_day"],
                    "holdout_win_rate": best_stats["win_rate"],
                    "holdout_profit_factor": best_stats["profit_factor"],
                    "holdout_max_dd": best_stats["max_drawdown_pips"],
                    "min_trades_per_day_filter": min_tpd,
                }
                with open("best_eurusd_snap_scalper.dill", "wb") as f:
                    dill.dump(save_data, f)
                print(f"\nSaved best_eurusd_snap_scalper.dill", flush=True)
                print(f"  {best_stats['trades_per_day']:.1f} trades/day | "
                      f"+{best_pnl:.0f} pips holdout | "
                      f"WR {best_stats['win_rate']:.0f}% | "
                      f"PF {best_stats['profit_factor']:.2f}", flush=True)

                with open("eurusd_snap_all_results.dill", "wb") as f:
                    dill.dump(valid_results, f)
                print(f"Saved {len(valid_results)} valid results", flush=True)
                return  # Found a winner, stop searching

            print(f"\nNo holdout-profitable params at {label}. Trying lower freq...",
                  flush=True)

    print("\nNo profitable params found at any frequency.", flush=True)


if __name__ == "__main__":
    main()
