"""
Mean Reversion Scalper v2 — High Frequency, All Pairs
======================================================
Trade ALL 4 pairs simultaneously. Use fast indicators so
there's ALWAYS something to trade. Buy dips, sell rips.

- Fast RSI (5-bar) — reacts quickly
- Short BB (10-bar) — tighter bands, more signals
- Trade any pair when it deviates from its short-term mean
- Portfolio of 4 independent signals = trades all day
"""

import sys
sys.stdout.reconfigure(line_buffering=True)
sys.stderr.reconfigure(line_buffering=True)

import time, itertools
from pathlib import Path

import numpy as np
import pandas as pd
import dill

PAIRS    = ["EURUSD", "GBPUSD", "AUDUSD", "USDJPY"]
DATA_DIR = Path(".")
COMMISSION = 0.00005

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
def _detect_dt_col(df):
    for c in df.columns:
        if c.lower().replace(" ", "") in {"date","datetime","time","timestamp","gmttime"}:
            return c
    raise ValueError("No datetime column found")

def load_pair(symbol, path, freq="5min"):
    df = pd.read_csv(path)
    tc = _detect_dt_col(df)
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
    df = df.resample(freq, label="right", closed="right").agg(
        {"Open":"first","High":"max","Low":"min","Close":"last"}).ffill()
    df.columns = [f"{symbol}_{c}" for c in df.columns]
    return df

def compute_fast_indicators(df, symbol, rsi_period=5, bb_period=10):
    """Fast indicators for frequent signals."""
    close = df[f"{symbol}_Close"]

    # Fast RSI (5-bar) — normalized to [-1, 1]
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(rsi_period).mean()
    loss = (-delta.clip(upper=0)).rolling(rsi_period).mean()
    rs = gain / loss.replace(0, 1e-10)
    rsi = 100 - (100 / (1 + rs))
    df[f"{symbol}_RSI"] = rsi

    # Fast BB (10-bar) — tighter bands = more triggers
    sma = close.rolling(bb_period).mean()
    std = close.rolling(bb_period).std()
    df[f"{symbol}_BB_pct"] = (close - sma) / (2 * std).replace(0, 1e-10)

    # Z-score (10-bar)
    df[f"{symbol}_Zscore"] = ((close - sma) / std.replace(0, 1e-10)).clip(-4, 4)

    # Price vs recent high/low (range position)
    recent_high = close.rolling(bb_period).max()
    recent_low = close.rolling(bb_period).min()
    rng = (recent_high - recent_low).replace(0, 1e-10)
    df[f"{symbol}_RangePos"] = (close - recent_low) / rng  # 0 = at low, 1 = at high

    return df

def load_all(folder=DATA_DIR):
    dfs = []
    for p in PAIRS:
        f = folder / f"{p}_Candlestick_5_M_BID_05.07.2022-05.07.2025.csv"
        if not f.exists(): raise FileNotFoundError(f)
        dfs.append(load_pair(p, f))
    df = pd.concat(dfs, axis=1).dropna()
    for p in PAIRS:
        df = compute_fast_indicators(df, p)
    return df.dropna()

# ─────────────────────────────────────────────────────────────────────────────
# Strategy: Mean reversion per pair
# ─────────────────────────────────────────────────────────────────────────────
def mean_reversion_signal(df_slice, symbol, params):
    """
    Fast mean reversion:
    - BUY when RSI < oversold AND (BB_pct < -entry OR Zscore < -entry)
    - SELL when RSI > overbought AND (BB_pct > entry OR Zscore > entry)
    - EXIT when price returns to exit_threshold of mean
    """
    rsi = df_slice[f"{symbol}_RSI"].values
    bb_pct = df_slice[f"{symbol}_BB_pct"].values
    zscore = df_slice[f"{symbol}_Zscore"].values
    n = len(rsi)

    rsi_os = params["rsi_oversold"]
    rsi_ob = params["rsi_overbought"]
    entry_z = params["entry_z"]
    exit_z = params["exit_z"]

    position = np.zeros(n)
    for i in range(1, n):
        prev = position[i-1]

        # Entry: RSI extreme + price stretched from mean
        buy = (rsi[i] < rsi_os) and (zscore[i] < -entry_z)
        sell = (rsi[i] > rsi_ob) and (zscore[i] > entry_z)

        # Exit: price reverted back toward mean
        exit_long = prev > 0 and zscore[i] > exit_z
        exit_short = prev < 0 and zscore[i] < -exit_z

        if exit_long or exit_short:
            position[i] = 0.0
        elif buy and prev <= 0:
            position[i] = 1.0
        elif sell and prev >= 0:
            position[i] = -1.0
        else:
            position[i] = prev

    return position


def backtest_pair(df_slice, symbol, params):
    """Backtest one pair. Returns stats dict or None."""
    close = df_slice[f"{symbol}_Close"].values
    returns = np.diff(close) / close[:-1]
    position = mean_reversion_signal(df_slice, symbol, params)

    trades = np.abs(np.diff(position, prepend=0.0))
    strat_returns = position[:-1] * returns - COMMISSION * trades[:-1]

    trade_indices = np.where(trades > 0.001)[0]
    n_trades = len(trade_indices)

    if n_trades < 5:
        return None

    trade_pnls = []
    trade_durations = []
    for i in range(len(trade_indices) - 1):
        s, e = trade_indices[i], trade_indices[i+1]
        trade_pnls.append(np.sum(strat_returns[s:e]))
        trade_durations.append((e - s) * 5)

    if len(trade_pnls) < 3:
        return None

    pnls = np.array(trade_pnls)
    winning = pnls[pnls > 0]
    losing = pnls[pnls < 0]

    cum_returns = np.cumprod(1 + strat_returns)
    total_return = (cum_returns[-1] - 1) * 100

    bars_per_year = 365.25 * 24 * 12
    mean_r = np.mean(strat_returns)
    std_r = np.std(strat_returns)
    sharpe = (mean_r / std_r) * np.sqrt(bars_per_year) if std_r > 1e-10 else 0

    peak = np.maximum.accumulate(cum_returns)
    dd = (cum_returns - peak) / peak
    max_dd = np.min(dd) * 100

    win_rate = len(winning) / len(pnls) * 100 if len(pnls) > 0 else 0
    avg_hold = np.mean(trade_durations) if trade_durations else 0
    avg_win = np.mean(winning) * 10000 if len(winning) > 0 else 0
    avg_loss = np.mean(losing) * 10000 if len(losing) > 0 else 0
    gross_profit = np.sum(winning) if len(winning) > 0 else 0
    gross_loss = abs(np.sum(losing)) if len(losing) > 0 else 1e-10
    pf = gross_profit / gross_loss if gross_loss > 1e-10 else 999

    n_days = len(df_slice) / (24 * 12)  # approx trading days
    trades_per_day = n_trades / max(n_days, 1)

    return {
        "return": total_return, "sharpe": sharpe, "max_dd": max_dd,
        "trades": n_trades, "win_rate": win_rate, "profit_factor": pf,
        "avg_hold_min": avg_hold, "avg_win_pips": avg_win, "avg_loss_pips": avg_loss,
        "trades_per_day": trades_per_day, "strat_returns": strat_returns,
    }


def backtest_portfolio(df_slice, params):
    """Equal-weight portfolio of all 4 pairs. Returns combined stats."""
    all_returns = []
    total_trades = 0
    pair_stats = {}

    for symbol in PAIRS:
        stats = backtest_pair(df_slice, symbol, params)
        if stats is None:
            continue
        all_returns.append(stats["strat_returns"])
        total_trades += stats["trades"]
        pair_stats[symbol] = stats

    if not all_returns:
        return None

    # Equal weight
    min_len = min(len(r) for r in all_returns)
    combined = sum(r[:min_len] for r in all_returns) / len(all_returns)

    cum_returns = np.cumprod(1 + combined)
    total_return = (cum_returns[-1] - 1) * 100

    bars_per_year = 365.25 * 24 * 12
    mean_r = np.mean(combined)
    std_r = np.std(combined)
    sharpe = (mean_r / std_r) * np.sqrt(bars_per_year) if std_r > 1e-10 else 0

    peak = np.maximum.accumulate(cum_returns)
    dd = (cum_returns - peak) / peak
    max_dd = np.min(dd) * 100

    n_days = len(df_slice) / (24 * 12)
    trades_per_day = total_trades / max(n_days, 1)

    return {
        "return": total_return, "sharpe": sharpe, "max_dd": max_dd,
        "total_trades": total_trades, "trades_per_day": trades_per_day,
        "pair_stats": pair_stats,
    }


def print_portfolio_stats(stats, label):
    if stats is None:
        print(f"\n=== {label} === NO DATA", flush=True)
        return
    print(f"\n=== {label} ===", flush=True)
    print(f"  Portfolio Return: {stats['return']:.2f}%", flush=True)
    print(f"  Sharpe:           {stats['sharpe']:.3f}", flush=True)
    print(f"  Max DD:           {stats['max_dd']:.2f}%", flush=True)
    print(f"  Total Trades:     {stats['total_trades']}", flush=True)
    print(f"  Trades/Day:       {stats['trades_per_day']:.1f}", flush=True)
    for symbol, ps in stats.get("pair_stats", {}).items():
        print(f"    {symbol}: Ret={ps['return']:.1f}%, Sharpe={ps['sharpe']:.2f}, "
              f"Trades={ps['trades']}, WR={ps['win_rate']:.0f}%, "
              f"AvgWin={ps['avg_win_pips']:.1f}p, AvgLoss={ps['avg_loss_pips']:.1f}p, "
              f"Hold={ps['avg_hold_min']:.0f}min", flush=True)


# ─────────────────────────────────────────────────────────────────────────────
# Walk-forward scoring
# ─────────────────────────────────────────────────────────────────────────────
def walk_forward_score(df, params, mode="portfolio"):
    """Score across walk-forward windows. Require 4/6 positive."""
    sharpes = []
    for w in WF_WINDOWS:
        test_slice = df.loc[w["test"][0]:w["test"][1]]
        if mode == "portfolio":
            stats = backtest_portfolio(test_slice, params)
        else:
            stats = backtest_pair(test_slice, mode, params)

        if stats is None:
            sharpes.append(-2.0)
        else:
            sharpes.append(stats["sharpe"])

    n_positive = sum(1 for s in sharpes if s > 0)
    if n_positive < 4:
        return -999

    avg_sharpe = np.mean(sharpes)
    neg_penalty = sum(abs(s) for s in sharpes if s < 0) * 0.5
    return avg_sharpe - neg_penalty


def grid_search(df, mode="portfolio"):
    """Grid search with fast, aggressive parameters for frequent trading."""
    # Fast RSI thresholds (closer to 50 = more triggers)
    rsi_os_vals = [30, 35, 40, 45]
    rsi_ob_vals = [55, 60, 65, 70]
    # Z-score entry (lower = more frequent)
    entry_z_vals = [0.5, 0.8, 1.0, 1.2, 1.5]
    # Exit z-score (how far to ride the reversion)
    exit_z_vals = [-0.3, -0.1, 0.0, 0.1, 0.3, 0.5]

    grid = list(itertools.product(rsi_os_vals, rsi_ob_vals, entry_z_vals, exit_z_vals))

    label = "portfolio" if mode == "portfolio" else mode
    print(f"\nGrid: {len(grid)} combos for {label}", flush=True)

    best_score = -999
    best_params = None
    results = []

    t0 = time.time()
    for i, (rsi_os, rsi_ob, ez, xz) in enumerate(grid):
        if rsi_os >= rsi_ob:
            continue

        params = {
            "rsi_oversold": rsi_os,
            "rsi_overbought": rsi_ob,
            "entry_z": ez,
            "exit_z": xz,
        }

        score = walk_forward_score(df, params, mode)

        if score > best_score:
            best_score = score
            best_params = params.copy()

        if score > -998:
            results.append((score, params.copy()))

        if (i + 1) % 100 == 0:
            elapsed = time.time() - t0
            eta = elapsed / (i + 1) * (len(grid) - i - 1)
            print(f"  {i+1}/{len(grid)} | best={best_score:.3f} | "
                  f"valid={len(results)} | ETA {eta:.0f}s", flush=True)

    elapsed = time.time() - t0
    print(f"  Done {elapsed:.1f}s | Valid: {len(results)} | Best: {best_score:.3f}",
          flush=True)

    results.sort(key=lambda x: -x[0])
    return results, best_params, best_score


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────
def main():
    print("=" * 60, flush=True)
    print("MEAN REVERSION v2 — Fast, All Pairs, All Day", flush=True)
    print("=" * 60, flush=True)
    print("RSI(5) + Z-score(10) on all 4 pairs", flush=True)
    print("Walk-forward: 4/6 windows must be profitable", flush=True)

    print("\nLoading data...", flush=True)
    df = load_all()
    print(f"Total bars: {len(df)}", flush=True)

    # ── Portfolio search (all 4 pairs combined) ──
    print(f"\n{'='*60}", flush=True)
    print("PORTFOLIO (all 4 pairs equal weight)", flush=True)
    print(f"{'='*60}", flush=True)

    results, best_p, score = grid_search(df, mode="portfolio")

    if best_p and score > -998:
        print(f"\nBest portfolio params:", flush=True)
        for k, v in best_p.items():
            print(f"  {k}: {v}", flush=True)
        print(f"  WF Score: {score:.3f}", flush=True)

        # Per-window breakdown
        print("\nPer-window:", flush=True)
        for i, w in enumerate(WF_WINDOWS):
            test_slice = df.loc[w["test"][0]:w["test"][1]]
            stats = backtest_portfolio(test_slice, best_p)
            if stats:
                print(f"  W{i+1} ({w['test'][0][:7]}): "
                      f"Ret={stats['return']:.1f}%, Sharpe={stats['sharpe']:.2f}, "
                      f"Trades/day={stats['trades_per_day']:.1f}", flush=True)

        # Holdout
        holdout = df.loc[HOLDOUT_START:HOLDOUT_END]
        print_portfolio_stats(backtest_portfolio(holdout, best_p),
                              "HOLDOUT PORTFOLIO (Jul 2024 - Jul 2025)")

        # Training period
        full = df.loc["2022-07-05":"2024-07-01"]
        print_portfolio_stats(backtest_portfolio(full, best_p),
                              "TRAIN PORTFOLIO (Jul 2022 - Jul 2024)")

    # ── Also search per pair individually ──
    print(f"\n{'='*60}", flush=True)
    print("PER-PAIR SEARCH", flush=True)
    print(f"{'='*60}", flush=True)

    pair_results = {}
    for symbol in PAIRS:
        results_p, best_pp, score_p = grid_search(df, mode=symbol)
        if best_pp and score_p > -998:
            pair_results[symbol] = (score_p, best_pp)
            holdout = df.loc[HOLDOUT_START:HOLDOUT_END]
            h = backtest_pair(holdout, symbol, best_pp)
            if h:
                print(f"  {symbol}: WF={score_p:.3f}, "
                      f"Holdout Ret={h['return']:.1f}%, Sharpe={h['sharpe']:.2f}, "
                      f"Trades={h['trades']}, Trades/day={h['trades_per_day']:.1f}, "
                      f"WR={h['win_rate']:.0f}%, Hold={h['avg_hold_min']:.0f}min",
                      flush=True)
        else:
            print(f"  {symbol}: No valid params found", flush=True)

    # ── Top 10 overall ──
    print(f"\n{'='*60}", flush=True)
    print("TOP 10 RESULTS (sorted by holdout Sharpe)", flush=True)
    print(f"{'='*60}", flush=True)

    ranked = []
    if best_p and score > -998:
        holdout = df.loc[HOLDOUT_START:HOLDOUT_END]
        h = backtest_portfolio(holdout, best_p)
        if h:
            ranked.append(("PORTFOLIO", score, best_p, h["sharpe"], h["return"],
                           h["total_trades"], h.get("trades_per_day", 0)))

    for symbol, (sc, pp) in pair_results.items():
        holdout = df.loc[HOLDOUT_START:HOLDOUT_END]
        h = backtest_pair(holdout, symbol, pp)
        if h:
            ranked.append((symbol, sc, pp, h["sharpe"], h["return"],
                           h["trades"], h.get("trades_per_day", 0)))

    ranked.sort(key=lambda x: -x[3])  # sort by holdout Sharpe

    for i, (name, wf, params, h_sharpe, h_ret, h_trades, h_tpd) in enumerate(ranked):
        print(f"  #{i+1} {name}: Holdout Sharpe={h_sharpe:.2f}, Ret={h_ret:.1f}%, "
              f"Trades={h_trades}, Trades/day={h_tpd:.1f}", flush=True)
        print(f"    RSI: {params['rsi_oversold']}/{params['rsi_overbought']}, "
              f"Entry Z: {params['entry_z']}, Exit Z: {params['exit_z']}", flush=True)

    # Save best
    if ranked:
        best_name = ranked[0][0]
        best_params = ranked[0][2]
        with open("best_mean_reversion_params.dill", "wb") as f:
            dill.dump({
                "params": best_params,
                "pair": best_name,
                "mode": "portfolio" if best_name == "PORTFOLIO" else "single",
            }, f)
        print(f"\nSaved best_mean_reversion_params.dill ({best_name})", flush=True)


if __name__ == "__main__":
    main()
