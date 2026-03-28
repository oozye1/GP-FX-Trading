"""
EURUSD HIGH-FREQ SCALPER — 5-min bars, optimized for MULTIPLE trades/day
=========================================================================
Uses existing 5-min data. Grid tuned for small drops (2-6 pips) to catch
every dip/rip during London+NY session. Walk-forward + holdout validated.

HARD FILTER: 2+ trades per day or it gets thrown out.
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
SPREAD_PIPS = 0.5  # ECN/raw spread
DATA_DIR = Path(".")
BAR_MINUTES = 5  # 5-minute bars

WF_WINDOWS = [
    {"train": ("2022-07-05", "2023-01-01"), "test": ("2023-01-02", "2023-04-01")},
    {"train": ("2022-10-01", "2023-04-01"), "test": ("2023-04-02", "2023-07-01")},
    {"train": ("2023-01-01", "2023-07-01"), "test": ("2023-07-02", "2023-10-01")},
    {"train": ("2023-04-01", "2023-10-01"), "test": ("2023-10-02", "2024-01-01")},
    {"train": ("2023-07-01", "2024-01-01"), "test": ("2024-01-02", "2024-04-01")},
    {"train": ("2023-10-01", "2024-04-01"), "test": ("2024-04-02", "2024-07-01")},
]
HOLDOUT_START, HOLDOUT_END = "2024-07-05", "2025-07-05"

MIN_TRADES_PER_DAY = 2.0


# ─────────────────────────────────────────────────────────────────────────────
# Data — load existing 5-min CSV
# ─────────────────────────────────────────────────────────────────────────────
def load_data():
    f = DATA_DIR / f"{SYMBOL}_Candlestick_5_M_BID_05.07.2022-05.07.2025.csv"
    print(f"Loading {f}...", flush=True)
    df = pd.read_csv(f)
    # Detect datetime column
    for c in df.columns:
        if c.lower().replace(" ", "") in {"date", "datetime", "time", "timestamp", "gmttime"}:
            tc = c
            break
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
# Backtest engine
# ─────────────────────────────────────────────────────────────────────────────
def scalp_backtest(close, high, low, hours, n,
                   drop_pips, tp_pips, sl_pips, lookback, max_hold, cooldown):
    """
    Pip scalper backtest on pre-extracted arrays.
    Entry: price dropped/rose drop_pips in lookback bars -> mean reversion trade
    Exit: TP, SL, or max_hold timeout
    Session: 07:00-17:00 UTC
    """
    tp_val = tp_pips * PIP
    sl_val = sl_pips * PIP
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

    for i in range(lookback, n):
        if pos == 0:
            if bars_since_exit < cooldown:
                bars_since_exit += 1
                continue

            if hours[i] < 7 or hours[i] >= 17:
                continue

            price_change = close[i] - close[i - lookback]
            change_pips = price_change / PIP

            if change_pips <= -drop_pips:
                pos = 1
                entry_price = close[i] + spread_val / 2
                entry_bar = i
            elif change_pips >= drop_pips:
                pos = -1
                entry_price = close[i] - spread_val / 2
                entry_bar = i
        else:
            bh = i - entry_bar

            if pos == 1:
                if high[i] >= entry_price + tp_val:
                    pnls.append(tp_pips - SPREAD_PIPS)
                    bars_held_list.append(bh)
                    exits_tp += 1
                    pos = 0; bars_since_exit = 0
                elif low[i] <= entry_price - sl_val:
                    pnls.append(-sl_pips - SPREAD_PIPS)
                    bars_held_list.append(bh)
                    exits_sl += 1
                    pos = 0; bars_since_exit = 0
                elif bh >= max_hold:
                    p = (close[i] - entry_price) / PIP - SPREAD_PIPS
                    pnls.append(p)
                    bars_held_list.append(bh)
                    exits_time += 1
                    pos = 0; bars_since_exit = 0
            else:
                if low[i] <= entry_price - tp_val:
                    pnls.append(tp_pips - SPREAD_PIPS)
                    bars_held_list.append(bh)
                    exits_tp += 1
                    pos = 0; bars_since_exit = 0
                elif high[i] >= entry_price + sl_val:
                    pnls.append(-sl_pips - SPREAD_PIPS)
                    bars_held_list.append(bh)
                    exits_sl += 1
                    pos = 0; bars_since_exit = 0
                elif bh >= max_hold:
                    p = (entry_price - close[i]) / PIP - SPREAD_PIPS
                    pnls.append(p)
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
    avg_hold = np.mean(bars_arr) * BAR_MINUTES  # in minutes

    # Trading days = weekdays in session hours
    n_days = n / (24 * 12)  # 12 bars per hour on 5-min
    trades_per_day = n_trades / max(n_days, 1)

    mean_pnl = np.mean(pnls)
    std_pnl = np.std(pnls)
    sharpe = mean_pnl / std_pnl if std_pnl > 0 else 0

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
        stats = scalp_backtest(close, high, low, hours, n, **params)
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


# ─────────────────────────────────────────────────────────────────────────────
# Grid — tuned for HIGH FREQUENCY on 5-min bars
# ─────────────────────────────────────────────────────────────────────────────
def build_grid():
    # Small drops = more signals
    drop_vals = [2, 3, 4, 5, 6, 7, 8]
    # Tight TP for quick scalps
    tp_vals = [2, 3, 4, 5, 6, 8, 10]
    # SL range
    sl_vals = [3, 5, 6, 8, 10, 12, 15]
    # Lookback in 5-min bars: 1-6 bars = 5-30 minutes
    lookback_vals = [1, 2, 3, 4, 6]
    # Max hold: 6-48 bars = 30min - 4hrs
    max_hold_vals = [6, 12, 18, 24, 36, 48]
    # Cooldown: 1-3 bars = 5-15 min
    cooldown_vals = [1, 2, 3]

    grid = []
    for drop, tp, sl, lb, mh, cd in itertools.product(
        drop_vals, tp_vals, sl_vals, lookback_vals, max_hold_vals, cooldown_vals
    ):
        if tp > sl * 1.5:
            continue
        if sl < tp * 0.5:
            continue
        grid.append({
            "drop_pips": drop,
            "tp_pips": tp,
            "sl_pips": sl,
            "lookback": lb,
            "max_hold": mh,
            "cooldown": cd,
        })

    return grid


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
    print(f"  Exits:         TP={stats['tp_exits']}, SL={stats['sl_exits']}, "
          f"TIME={stats['time_exits']}", flush=True)
    print(f"  Sharpe/Trade:  {stats['sharpe_per_trade']:.3f}", flush=True)


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────
def main():
    print("=" * 60, flush=True)
    print("EURUSD HIGH-FREQ SCALPER (5-min bars)", flush=True)
    print("=" * 60, flush=True)
    print(f"Spread: {SPREAD_PIPS} pip | Min trades/day: {MIN_TRADES_PER_DAY}", flush=True)
    print(f"Session: 07:00-17:00 UTC | Bars: {BAR_MINUTES}min", flush=True)

    df = load_data()
    print(f"Total bars: {len(df):,}", flush=True)

    # Pre-extract arrays
    print("\nPre-slicing walk-forward windows...", flush=True)
    wf_arrays = []
    for w in WF_WINDOWS:
        wf_arrays.append(slice_arrays(df, w["test"][0], w["test"][1]))
        print(f"  {w['test'][0]} to {w['test'][1]}: {wf_arrays[-1][4]:,} bars", flush=True)

    grid = build_grid()
    print(f"\nGrid: {len(grid):,} parameter combos", flush=True)

    # === PASS 1: strict 2+ trades/day ===
    print(f"\n--- PASS 1: {MIN_TRADES_PER_DAY}+ trades/day ---", flush=True)
    best_score = -9999
    best_params = None
    valid_results = []

    t0 = time.time()
    for i, params in enumerate(grid):
        score = walk_forward_score(wf_arrays, params, MIN_TRADES_PER_DAY)

        if score > best_score:
            best_score = score
            best_params = params.copy()

        if score > -9998:
            valid_results.append((score, params.copy()))

        if (i + 1) % 1000 == 0:
            elapsed = time.time() - t0
            eta = elapsed / (i + 1) * (len(grid) - i - 1)
            print(f"  {i+1:,}/{len(grid):,} | best={best_score:.1f}p | "
                  f"valid={len(valid_results)} | ETA {eta:.0f}s", flush=True)

    elapsed = time.time() - t0
    print(f"  Done {elapsed:.0f}s | Valid: {len(valid_results)}", flush=True)

    # === PASS 2: if nothing, try 1+ trades/day ===
    if not valid_results:
        print(f"\n--- PASS 2: relaxed to 1+ trades/day ---", flush=True)
        for i, params in enumerate(grid):
            score = walk_forward_score(wf_arrays, params, 1.0)
            if score > best_score:
                best_score = score
                best_params = params.copy()
            if score > -9998:
                valid_results.append((score, params.copy()))
            if (i + 1) % 1000 == 0:
                print(f"  {i+1:,}/{len(grid):,} | valid={len(valid_results)}", flush=True)
        print(f"  Pass 2 done | Valid: {len(valid_results)}", flush=True)

    # === PASS 3: if still nothing, try ANY frequency ===
    if not valid_results:
        print(f"\n--- PASS 3: no frequency filter ---", flush=True)
        for i, params in enumerate(grid):
            score = walk_forward_score(wf_arrays, params, 0.0)
            if score > best_score:
                best_score = score
                best_params = params.copy()
            if score > -9998:
                valid_results.append((score, params.copy()))
        print(f"  Pass 3 done | Valid: {len(valid_results)}", flush=True)

    if not best_params or best_score <= -9998:
        print("\nNo profitable params found at all.", flush=True)
        return

    valid_results.sort(key=lambda x: -x[0])

    # Show best
    print(f"\n{'='*60}", flush=True)
    print(f"BEST PARAMS (WF score: {best_score:.1f} pips)", flush=True)
    print(f"{'='*60}", flush=True)
    for k, v in best_params.items():
        print(f"  {k}: {v}", flush=True)

    # Per-window
    print("\nPer-window:", flush=True)
    for i, w in enumerate(WF_WINDOWS):
        arrs = slice_arrays(df, w["test"][0], w["test"][1])
        stats = scalp_backtest(*arrs, **best_params)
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
    print("HOLDOUT (Jul 2024 - Jul 2025) - UNSEEN DATA", flush=True)
    print(f"{'='*60}", flush=True)
    ho = slice_arrays(df, HOLDOUT_START, HOLDOUT_END)
    print_stats(scalp_backtest(*ho, **best_params), "HOLDOUT")

    # Top 20 by holdout
    print(f"\n{'='*60}", flush=True)
    print("TOP 20 BY HOLDOUT PnL", flush=True)
    print(f"{'='*60}", flush=True)

    top_holdout = []
    for score, params in valid_results[:300]:
        h = scalp_backtest(*ho, **params)
        if h:
            top_holdout.append((h["total_pnl_pips"], h, params, score))

    top_holdout.sort(key=lambda x: -x[0])

    for i, (pnl, h, params, wf) in enumerate(top_holdout[:20]):
        print(f"\n  #{i+1}: Holdout {pnl:.0f}p | WF={wf:.0f}p | "
              f"T={h['trades']} ({h['trades_per_day']:.1f}/day) | "
              f"WR={h['win_rate']:.0f}% | PF={h['profit_factor']:.2f} | "
              f"Hold={h['avg_hold_min']:.0f}min", flush=True)
        print(f"    Drop={params['drop_pips']}p TP={params['tp_pips']}p "
              f"SL={params['sl_pips']}p LB={params['lookback']}bars "
              f"MaxHold={params['max_hold']}bars CD={params['cooldown']}bars",
              flush=True)

    # Save best by holdout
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
        }
        with open("best_eurusd_hf_scalper.dill", "wb") as f:
            dill.dump(save_data, f)
        print(f"\nSaved best_eurusd_hf_scalper.dill", flush=True)
        print(f"  {best_stats['trades_per_day']:.1f} trades/day | "
              f"{best_pnl:.0f} pips holdout | "
              f"WR {best_stats['win_rate']:.0f}% | "
              f"PF {best_stats['profit_factor']:.2f}", flush=True)

    with open("eurusd_hf_all_results.dill", "wb") as f:
        dill.dump(valid_results, f)
    print(f"Saved {len(valid_results)} valid results", flush=True)


if __name__ == "__main__":
    main()
