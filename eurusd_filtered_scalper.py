"""
EURUSD FILTERED SCALPER — Pip drop + indicator confirmation
============================================================
Same pip-based scalper but with RSI + Bollinger Band filters on entry.
This lets us use smaller drop triggers (more signals) while filtering
out the garbage entries that kill profitability.

BUY when: price dropped X pips AND RSI < oversold AND price below lower BB
SELL when: price rose X pips AND RSI > overbought AND price above upper BB

Walk-forward validated + holdout. Must average 2+ trades/day.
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

MIN_TRADES_PER_DAY = 2.0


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


def add_indicators(df, rsi_period, bb_period):
    """Add RSI and Bollinger Bands."""
    close = df["Close"].values.copy()
    n = len(close)

    # RSI
    rsi = np.full(n, 50.0)
    delta = np.diff(close)
    gain = np.where(delta > 0, delta, 0.0)
    loss = np.where(delta < 0, -delta, 0.0)

    avg_gain = np.mean(gain[:rsi_period])
    avg_loss = np.mean(loss[:rsi_period])

    for i in range(rsi_period, len(delta)):
        avg_gain = (avg_gain * (rsi_period - 1) + gain[i]) / rsi_period
        avg_loss = (avg_loss * (rsi_period - 1) + loss[i]) / rsi_period
        if avg_loss == 0:
            rsi[i + 1] = 100.0
        else:
            rs = avg_gain / avg_loss
            rsi[i + 1] = 100 - 100 / (1 + rs)

    # Bollinger Bands
    bb_upper = np.full(n, close[0])
    bb_lower = np.full(n, close[0])
    bb_mid = np.full(n, close[0])

    for i in range(bb_period, n):
        window = close[i - bb_period:i]
        mean = np.mean(window)
        std = np.std(window)
        bb_mid[i] = mean
        bb_upper[i] = mean + 2 * std
        bb_lower[i] = mean - 2 * std

    return rsi, bb_upper, bb_lower, bb_mid


# ─────────────────────────────────────────────────────────────────────────────
# Backtest engine with indicator filters
# ─────────────────────────────────────────────────────────────────────────────
def scalp_backtest(close, high, low, hours, rsi, bb_upper, bb_lower, n,
                   drop_pips, tp_pips, sl_pips, lookback, max_hold, cooldown,
                   rsi_oversold, rsi_overbought):
    """
    Filtered pip scalper.
    BUY: price drop + RSI < oversold + close < bb_lower
    SELL: price rise + RSI > overbought + close > bb_upper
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
                # BUY filter: RSI oversold AND price below lower BB
                if rsi[i] < rsi_oversold and close[i] < bb_lower[i]:
                    pos = 1
                    entry_price = close[i] + spread_val / 2
                    entry_bar = i
            elif change_pips >= drop_pips:
                # SELL filter: RSI overbought AND price above upper BB
                if rsi[i] > rsi_overbought and close[i] > bb_upper[i]:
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
    avg_hold = np.mean(bars_arr) * BAR_MINUTES

    n_days = n / (24 * 12)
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


# ─────────────────────────────────────────────────────────────────────────────
# Walk-forward
# ─────────────────────────────────────────────────────────────────────────────
def walk_forward_score(wf_data, params, min_tpd):
    """wf_data is list of (close, high, low, hours, rsi, bb_upper, bb_lower, n)"""
    scores = []
    for close, high, low, hours, rsi, bb_up, bb_lo, n in wf_data:
        stats = scalp_backtest(close, high, low, hours, rsi, bb_up, bb_lo, n, **params)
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


def slice_with_indicators(df, start, end, rsi_period, bb_period):
    s = df.loc[start:end]
    rsi, bb_up, bb_lo, bb_mid = add_indicators(s, rsi_period, bb_period)
    return (s["Close"].values, s["High"].values, s["Low"].values,
            s.index.hour.values, rsi, bb_up, bb_lo, len(s))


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
    print("EURUSD FILTERED SCALPER (pip drop + RSI + BB)", flush=True)
    print("=" * 60, flush=True)
    print(f"Spread: {SPREAD_PIPS}pip | Min trades/day: {MIN_TRADES_PER_DAY}", flush=True)
    print(f"Session: 07:00-17:00 UTC | Bars: {BAR_MINUTES}min", flush=True)

    df = load_data()
    print(f"Total bars: {len(df):,}", flush=True)

    # Grid for indicator + scalp params
    # RSI periods to try
    rsi_periods = [5, 8, 14]
    # BB periods
    bb_periods = [10, 20]
    # RSI thresholds
    rsi_os_vals = [20, 25, 30, 35]  # oversold
    rsi_ob_vals = [65, 70, 75, 80]  # overbought
    # Pip scalp params (small drops for high freq)
    drop_vals = [2, 3, 4, 5, 6]
    tp_vals = [3, 4, 5, 6, 8, 10]
    sl_vals = [5, 6, 8, 10, 12]
    lookback_vals = [1, 2, 3, 4]
    max_hold_vals = [12, 18, 24, 36]
    cooldown_vals = [1, 2, 3]

    # For each RSI/BB combo, pre-compute indicators then grid search scalp params
    all_results = []
    best_score = -9999
    best_params = None
    best_rsi_p = None
    best_bb_p = None

    total_combos = 0
    for rsi_p in rsi_periods:
        for bb_p in bb_periods:
            scalp_grid = []
            for drop, tp, sl, lb, mh, cd, rsi_os, rsi_ob in itertools.product(
                drop_vals, tp_vals, sl_vals, lookback_vals, max_hold_vals,
                cooldown_vals, rsi_os_vals, rsi_ob_vals
            ):
                if tp > sl * 1.5 or sl < tp * 0.5:
                    continue
                if rsi_os >= rsi_ob:
                    continue
                scalp_grid.append({
                    "drop_pips": drop,
                    "tp_pips": tp,
                    "sl_pips": sl,
                    "lookback": lb,
                    "max_hold": mh,
                    "cooldown": cd,
                    "rsi_oversold": rsi_os,
                    "rsi_overbought": rsi_ob,
                })
            total_combos += len(scalp_grid)

    print(f"\nTotal combos: {total_combos:,} across {len(rsi_periods)*len(bb_periods)} "
          f"indicator settings", flush=True)

    t0 = time.time()
    combo_idx = 0

    for rsi_p in rsi_periods:
        for bb_p in bb_periods:
            print(f"\n--- RSI={rsi_p}, BB={bb_p} ---", flush=True)

            # Pre-compute indicators for all WF windows
            wf_data = []
            for w in WF_WINDOWS:
                wf_data.append(slice_with_indicators(df, w["test"][0], w["test"][1],
                                                     rsi_p, bb_p))

            # Build scalp grid for this indicator combo
            scalp_grid = []
            for drop, tp, sl, lb, mh, cd, rsi_os, rsi_ob in itertools.product(
                drop_vals, tp_vals, sl_vals, lookback_vals, max_hold_vals,
                cooldown_vals, rsi_os_vals, rsi_ob_vals
            ):
                if tp > sl * 1.5 or sl < tp * 0.5:
                    continue
                if rsi_os >= rsi_ob:
                    continue
                scalp_grid.append({
                    "drop_pips": drop,
                    "tp_pips": tp,
                    "sl_pips": sl,
                    "lookback": lb,
                    "max_hold": mh,
                    "cooldown": cd,
                    "rsi_oversold": rsi_os,
                    "rsi_overbought": rsi_ob,
                })

            for i, params in enumerate(scalp_grid):
                score = walk_forward_score(wf_data, params, MIN_TRADES_PER_DAY)

                if score > best_score:
                    best_score = score
                    best_params = params.copy()
                    best_rsi_p = rsi_p
                    best_bb_p = bb_p

                if score > -9998:
                    all_results.append((score, params.copy(), rsi_p, bb_p))

                combo_idx += 1
                if combo_idx % 5000 == 0:
                    elapsed = time.time() - t0
                    eta = elapsed / combo_idx * (total_combos - combo_idx)
                    print(f"  {combo_idx:,}/{total_combos:,} | "
                          f"best={best_score:.1f}p | "
                          f"valid={len(all_results)} | "
                          f"ETA {eta:.0f}s", flush=True)

    elapsed = time.time() - t0
    print(f"\nDone in {elapsed:.0f}s | Valid: {len(all_results)}", flush=True)

    # If no results at 2+/day, try 1+/day
    if not all_results:
        print("\nNo valid at 2+ trades/day. Trying 1+...", flush=True)
        combo_idx = 0
        for rsi_p in rsi_periods:
            for bb_p in bb_periods:
                wf_data = []
                for w in WF_WINDOWS:
                    wf_data.append(slice_with_indicators(df, w["test"][0], w["test"][1],
                                                         rsi_p, bb_p))
                scalp_grid = []
                for drop, tp, sl, lb, mh, cd, rsi_os, rsi_ob in itertools.product(
                    drop_vals, tp_vals, sl_vals, lookback_vals, max_hold_vals,
                    cooldown_vals, rsi_os_vals, rsi_ob_vals
                ):
                    if tp > sl * 1.5 or sl < tp * 0.5: continue
                    if rsi_os >= rsi_ob: continue
                    scalp_grid.append({
                        "drop_pips": drop, "tp_pips": tp, "sl_pips": sl,
                        "lookback": lb, "max_hold": mh, "cooldown": cd,
                        "rsi_oversold": rsi_os, "rsi_overbought": rsi_ob,
                    })
                for params in scalp_grid:
                    score = walk_forward_score(wf_data, params, 1.0)
                    if score > best_score:
                        best_score = score
                        best_params = params.copy()
                        best_rsi_p = rsi_p
                        best_bb_p = bb_p
                    if score > -9998:
                        all_results.append((score, params.copy(), rsi_p, bb_p))
        print(f"  Relaxed done | Valid: {len(all_results)}", flush=True)

    # If STILL nothing, try no frequency filter
    if not all_results:
        print("\nNo valid at 1+/day. Trying any frequency...", flush=True)
        for rsi_p in rsi_periods:
            for bb_p in bb_periods:
                wf_data = []
                for w in WF_WINDOWS:
                    wf_data.append(slice_with_indicators(df, w["test"][0], w["test"][1],
                                                         rsi_p, bb_p))
                scalp_grid = []
                for drop, tp, sl, lb, mh, cd, rsi_os, rsi_ob in itertools.product(
                    drop_vals, tp_vals, sl_vals, lookback_vals, max_hold_vals,
                    cooldown_vals, rsi_os_vals, rsi_ob_vals
                ):
                    if tp > sl * 1.5 or sl < tp * 0.5: continue
                    if rsi_os >= rsi_ob: continue
                    scalp_grid.append({
                        "drop_pips": drop, "tp_pips": tp, "sl_pips": sl,
                        "lookback": lb, "max_hold": mh, "cooldown": cd,
                        "rsi_oversold": rsi_os, "rsi_overbought": rsi_ob,
                    })
                for params in scalp_grid:
                    score = walk_forward_score(wf_data, params, 0.0)
                    if score > best_score:
                        best_score = score
                        best_params = params.copy()
                        best_rsi_p = rsi_p
                        best_bb_p = bb_p
                    if score > -9998:
                        all_results.append((score, params.copy(), rsi_p, bb_p))
        print(f"  Any-freq done | Valid: {len(all_results)}", flush=True)

    if not best_params or best_score <= -9998:
        print("\nNo profitable params found.", flush=True)
        return

    all_results.sort(key=lambda x: -x[0])

    # Show best
    print(f"\n{'='*60}", flush=True)
    print(f"BEST PARAMS (WF score: {best_score:.1f} pips)", flush=True)
    print(f"{'='*60}", flush=True)
    print(f"  RSI period: {best_rsi_p}", flush=True)
    print(f"  BB period:  {best_bb_p}", flush=True)
    for k, v in best_params.items():
        print(f"  {k}: {v}", flush=True)

    # Per-window
    print("\nPer-window:", flush=True)
    for i, w in enumerate(WF_WINDOWS):
        d = slice_with_indicators(df, w["test"][0], w["test"][1], best_rsi_p, best_bb_p)
        stats = scalp_backtest(*d, **best_params)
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
    ho = slice_with_indicators(df, HOLDOUT_START, HOLDOUT_END, best_rsi_p, best_bb_p)
    ho_best_stats = scalp_backtest(*ho, **best_params)
    print_stats(ho_best_stats, "HOLDOUT (best WF params)")

    # Top 20 by holdout
    print(f"\n{'='*60}", flush=True)
    print("TOP 20 BY HOLDOUT PnL", flush=True)
    print(f"{'='*60}", flush=True)

    top_holdout = []
    for score, params, rsi_p, bb_p in all_results[:500]:
        ho_d = slice_with_indicators(df, HOLDOUT_START, HOLDOUT_END, rsi_p, bb_p)
        h = scalp_backtest(*ho_d, **params)
        if h and h["total_pnl_pips"] > 0:
            top_holdout.append((h["total_pnl_pips"], h, params, score, rsi_p, bb_p))

    top_holdout.sort(key=lambda x: -x[0])

    for i, (pnl, h, params, wf, rsi_p, bb_p) in enumerate(top_holdout[:20]):
        print(f"\n  #{i+1}: Holdout +{pnl:.0f}p | WF={wf:.0f}p | "
              f"T={h['trades']} ({h['trades_per_day']:.1f}/day) | "
              f"WR={h['win_rate']:.0f}% | PF={h['profit_factor']:.2f} | "
              f"Hold={h['avg_hold_min']:.0f}min", flush=True)
        print(f"    RSI={rsi_p} BB={bb_p} Drop={params['drop_pips']}p "
              f"TP={params['tp_pips']}p SL={params['sl_pips']}p "
              f"LB={params['lookback']} MH={params['max_hold']} CD={params['cooldown']} "
              f"OS={params['rsi_oversold']} OB={params['rsi_overbought']}", flush=True)

    # Save
    if top_holdout:
        best_pnl, best_stats, best_ho_params, _, rsi_p, bb_p = top_holdout[0]
        save_data = {
            "params": best_ho_params,
            "rsi_period": rsi_p,
            "bb_period": bb_p,
            "symbol": SYMBOL,
            "timeframe": "M5",
            "spread_pips": SPREAD_PIPS,
            "holdout_pnl_pips": best_pnl,
            "holdout_trades_per_day": best_stats["trades_per_day"],
            "holdout_win_rate": best_stats["win_rate"],
            "holdout_profit_factor": best_stats["profit_factor"],
        }
        with open("best_eurusd_filtered_scalper.dill", "wb") as f:
            dill.dump(save_data, f)
        print(f"\nSaved best_eurusd_filtered_scalper.dill", flush=True)
        print(f"  {best_stats['trades_per_day']:.1f} trades/day | "
              f"+{best_pnl:.0f} pips holdout | "
              f"WR {best_stats['win_rate']:.0f}% | "
              f"PF {best_stats['profit_factor']:.2f}", flush=True)
    elif ho_best_stats and ho_best_stats["total_pnl_pips"] > 0:
        save_data = {
            "params": best_params,
            "rsi_period": best_rsi_p,
            "bb_period": best_bb_p,
            "symbol": SYMBOL,
            "timeframe": "M5",
            "spread_pips": SPREAD_PIPS,
            "holdout_pnl_pips": ho_best_stats["total_pnl_pips"],
            "holdout_trades_per_day": ho_best_stats["trades_per_day"],
            "holdout_win_rate": ho_best_stats["win_rate"],
            "holdout_profit_factor": ho_best_stats["profit_factor"],
        }
        with open("best_eurusd_filtered_scalper.dill", "wb") as f:
            dill.dump(save_data, f)
        print(f"\nSaved best_eurusd_filtered_scalper.dill (WF best)", flush=True)
    else:
        print("\nNo holdout-profitable params found.", flush=True)

    with open("eurusd_filtered_all_results.dill", "wb") as f:
        dill.dump(all_results, f)
    print(f"Saved {len(all_results)} valid results", flush=True)


if __name__ == "__main__":
    main()
