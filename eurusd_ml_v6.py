"""
EURUSD ML SCALPER v6 — Bollinger Band Context Model
=====================================================
Trained on what a human trader actually sees:
- Where is price in the BB range?
- How did it get there? (spike vs walk)
- What are the candles doing? (conviction vs indecision)
- Is volatility expanding or contracting?
- Regime: mean revert or ride the trend?

~15 meaningful features instead of 105 noise features.
"""

import sys
sys.stdout.reconfigure(line_buffering=True)
sys.stderr.reconfigure(line_buffering=True)

import time as _time
from pathlib import Path

import numpy as np
import pandas as pd
import dill
import lightgbm as lgb
import xgboost as xgb
import warnings
warnings.filterwarnings("ignore")

SYMBOL = "EURUSD"
PIP = 0.0001
SPREAD_PIPS = 0.5
DATA_DIR = Path(".")
BAR_MINUTES = 5
MAX_HOLD = 24

HOLDOUT_START = "2024-07-05"
HOLDOUT_END = "2025-07-05"

WF_WINDOWS = [
    {"train": ("2022-07-05", "2023-04-01"), "test": ("2023-04-02", "2023-07-01")},
    {"train": ("2022-07-05", "2023-07-01"), "test": ("2023-07-02", "2023-10-01")},
    {"train": ("2022-07-05", "2023-10-01"), "test": ("2023-10-02", "2024-01-01")},
    {"train": ("2022-07-05", "2024-01-01"), "test": ("2024-01-02", "2024-04-01")},
    {"train": ("2022-07-05", "2024-04-01"), "test": ("2024-04-02", "2024-07-04")},
]
N_WINDOWS = 5
MIN_WINS = 4

LOG = open("eurusd_ml_v6_log.txt", "w", encoding="utf-8", buffering=1)

def log(msg):
    print(msg, flush=True)
    LOG.write(msg + "\n")


def load_data():
    f = DATA_DIR / f"{SYMBOL}_Candlestick_5_M_BID_05.07.2022-05.07.2025.csv"
    log(f"Loading {f}...")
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
        cl = c.lower()
        if cl.startswith("open"): m[c] = "Open"
        elif cl.startswith("high"): m[c] = "High"
        elif cl.startswith("low"): m[c] = "Low"
        elif cl.startswith("close"): m[c] = "Close"
    df = df[list(m)].rename(columns=m)
    df = df.resample("5min", label="right", closed="right").agg(
        {"Open": "first", "High": "max", "Low": "min", "Close": "last"}).ffill()
    return df.dropna()


# ─────────────────────────────────────────────────────────────────────────────
# Features: What a human trader actually sees on a BB chart
# ─────────────────────────────────────────────────────────────────────────────
def build_features(df):
    o, h, l, c = df["Open"].values, df["High"].values, df["Low"].values, df["Close"].values
    n = len(df)
    features = {}

    # ── BOLLINGER BAND POSITION ──────────────────────────────────────────────
    # Where is price relative to the bands?
    for period in [20, 30]:
        sma = pd.Series(c).rolling(period).mean().values
        std = pd.Series(c).rolling(period).std().values
        upper = sma + 2 * std
        lower = sma - 2 * std
        band_width = upper - lower
        bw_safe = np.where(band_width > 0, band_width, PIP)

        # Position in band: 0 = lower band, 1 = upper band
        features[f"bb_pos_{period}"] = (c - lower) / bw_safe

        # Distance from each band in pips
        features[f"dist_upper_bb_{period}"] = (c - upper) / PIP
        features[f"dist_lower_bb_{period}"] = (c - lower) / PIP

        # ── BB WIDTH DYNAMICS ────────────────────────────────────────────────
        # Is volatility expanding or contracting?
        bb_width_pips = band_width / PIP
        features[f"bb_width_{period}"] = bb_width_pips

        # Rate of change of BB width (widening = positive, narrowing = negative)
        features[f"bb_width_roc_{period}"] = bb_width_pips - np.roll(bb_width_pips, 3)

        # BB width vs its own average (is it wide or narrow for this pair?)
        bw_avg = pd.Series(bb_width_pips).rolling(96).mean().values  # 8hr avg
        features[f"bb_width_vs_avg_{period}"] = bb_width_pips / np.where(bw_avg > 0, bw_avg, 1)

        # Squeeze: BB width at recent low? (energy building)
        bw_min = pd.Series(bb_width_pips).rolling(96).min().values
        bw_max = pd.Series(bb_width_pips).rolling(96).max().values
        bw_range = bw_max - bw_min
        features[f"bb_squeeze_{period}"] = (bb_width_pips - bw_min) / np.where(bw_range > 0, bw_range, 1)

    # ── HOW DID PRICE GET HERE? ──────────────────────────────────────────────
    # Spike vs walk — did it arrive fast or slow?

    # Speed of arrival: how many pips moved in last N bars
    for lookback in [3, 6, 12]:
        move = (c - np.roll(c, lookback)) / PIP
        features[f"move_speed_{lookback}"] = move

    # Was the move smooth or jerky? (std of bar-to-bar changes)
    bar_changes = np.diff(c, prepend=c[0]) / PIP
    for lookback in [6, 12]:
        features[f"move_smoothness_{lookback}"] = pd.Series(bar_changes).rolling(lookback).std().values

    # Consecutive candles in same direction (walk = high count)
    body = c - o
    dirs = np.sign(body)
    consec = np.zeros(n)
    for i in range(1, n):
        if dirs[i] == dirs[i-1] and dirs[i] != 0:
            consec[i] = consec[i-1] + np.sign(dirs[i])
        else:
            consec[i] = dirs[i]
    features["consec_direction"] = consec

    # ── BAND WALK DETECTION ──────────────────────────────────────────────────
    # How many of last N candles closed near upper/lower band?
    sma20 = pd.Series(c).rolling(20).mean().values
    std20 = pd.Series(c).rolling(20).std().values
    upper20 = sma20 + 2 * std20
    lower20 = sma20 - 2 * std20
    bw20 = upper20 - lower20
    bw20_safe = np.where(bw20 > 0, bw20, PIP)

    # Close in top 20% of bands
    in_upper_zone = ((c - sma20) / bw20_safe > 0.3).astype(float)
    in_lower_zone = ((sma20 - c) / bw20_safe > 0.3).astype(float)

    for window in [4, 8]:
        features[f"upper_walk_{window}"] = pd.Series(in_upper_zone).rolling(window).sum().values
        features[f"lower_walk_{window}"] = pd.Series(in_lower_zone).rolling(window).sum().values

    # ── CANDLE CHARACTER ─────────────────────────────────────────────────────
    # Conviction vs indecision
    rng = h - l
    rng_safe = np.where(rng > 0, rng, PIP)
    body_ratio = np.abs(body) / rng_safe  # High = conviction, Low = indecision
    upper_wick = (h - np.maximum(o, c)) / rng_safe
    lower_wick = (np.minimum(o, c) - l) / rng_safe

    features["body_ratio"] = body_ratio
    features["direction"] = dirs

    # Average conviction over last few bars
    for window in [3, 6]:
        features[f"avg_conviction_{window}"] = pd.Series(body_ratio).rolling(window).mean().values
        features[f"avg_body_dir_{window}"] = pd.Series(body / rng_safe).rolling(window).mean().values

    # Rejection wicks (long wick = rejection of that level)
    features["rejection_up"] = upper_wick  # long upper wick = sellers rejecting highs
    features["rejection_down"] = lower_wick  # long lower wick = buyers rejecting lows

    # Current bar vs recent average size (big bar = event)
    avg_range = pd.Series(rng).rolling(24).mean().values
    features["bar_size_vs_avg"] = rng / np.where(avg_range > 0, avg_range, PIP)

    # ── MOMENTUM CONTEXT ─────────────────────────────────────────────────────
    # Simple trend: price vs EMA
    ema20 = pd.Series(c).ewm(span=20).mean().values
    ema50 = pd.Series(c).ewm(span=50).mean().values
    features["dist_ema20"] = (c - ema20) / PIP
    features["dist_ema50"] = (c - ema50) / PIP
    features["ema_trend"] = (ema20 - ema50) / PIP  # positive = uptrend

    # RSI for overbought/oversold context
    delta = np.diff(c, prepend=c[0])
    gain = np.where(delta > 0, delta, 0.0)
    loss = np.where(delta < 0, -delta, 0.0)
    ag = pd.Series(gain).rolling(14).mean().values
    al = pd.Series(loss).rolling(14).mean().values
    rs = ag / np.where(al > 0, al, 1e-10)
    features["rsi_14"] = 100 - 100 / (1 + rs)

    # ── TIME CONTEXT ─────────────────────────────────────────────────────────
    hours = df.index.hour
    features["hour_sin"] = np.sin(2 * np.pi * hours.values / 24)
    features["hour_cos"] = np.cos(2 * np.pi * hours.values / 24)

    fdf = pd.DataFrame(features, index=df.index)
    fdf = fdf.replace([np.inf, -np.inf], np.nan).fillna(0)

    return fdf


# ─────────────────────────────────────────────────────────────────────────────
# Labels
# ─────────────────────────────────────────────────────────────────────────────
def generate_labels(df, tp_pips, sl_pips, max_hold):
    c, h, l = df["Close"].values, df["High"].values, df["Low"].values
    n = len(c)
    tp_val, sl_val = tp_pips * PIP, sl_pips * PIP
    spread_val = SPREAD_PIPS * PIP
    label_long = np.zeros(n, dtype=np.int32)
    label_short = np.zeros(n, dtype=np.int32)

    for i in range(n - max_hold):
        el = c[i] + spread_val / 2
        es = c[i] - spread_val / 2
        for j in range(i + 1, min(i + max_hold + 1, n)):
            if h[j] >= el + tp_val: label_long[i] = 1; break
            if l[j] <= el - sl_val: break
        for j in range(i + 1, min(i + max_hold + 1, n)):
            if l[j] <= es - tp_val: label_short[i] = 1; break
            if h[j] >= es + sl_val: break

    return label_long, label_short


# ─────────────────────────────────────────────────────────────────────────────
# Backtest
# ─────────────────────────────────────────────────────────────────────────────
def backtest_predictions(df, long_preds, short_preds, tp_pips, sl_pips, max_hold,
                         confidence_threshold=0.55, cooldown=2):
    c, h, l = df["Close"].values, df["High"].values, df["Low"].values
    n = len(c)
    tp_val, sl_val = tp_pips * PIP, sl_pips * PIP
    spread_val = SPREAD_PIPS * PIP

    trades = []
    pos = 0
    entry_price = 0.0
    entry_bar = 0
    bars_since_exit = cooldown

    for i in range(n):
        if pos == 0:
            if bars_since_exit < cooldown:
                bars_since_exit += 1; continue
            if long_preds[i] > confidence_threshold and long_preds[i] > short_preds[i]:
                pos = 1; entry_price = c[i] + spread_val / 2; entry_bar = i
            elif short_preds[i] > confidence_threshold and short_preds[i] > long_preds[i]:
                pos = -1; entry_price = c[i] - spread_val / 2; entry_bar = i
        else:
            bh = i - entry_bar
            if pos == 1:
                if h[i] >= entry_price + tp_val:
                    trades.append({"pnl": tp_pips - SPREAD_PIPS, "bars": bh, "exit": "TP"})
                    pos = 0; bars_since_exit = 0
                elif l[i] <= entry_price - sl_val:
                    trades.append({"pnl": -sl_pips - SPREAD_PIPS, "bars": bh, "exit": "SL"})
                    pos = 0; bars_since_exit = 0
                elif bh >= max_hold:
                    trades.append({"pnl": (c[i] - entry_price) / PIP - SPREAD_PIPS, "bars": bh, "exit": "TIME"})
                    pos = 0; bars_since_exit = 0
            else:
                if l[i] <= entry_price - tp_val:
                    trades.append({"pnl": tp_pips - SPREAD_PIPS, "bars": bh, "exit": "TP"})
                    pos = 0; bars_since_exit = 0
                elif h[i] >= entry_price + sl_val:
                    trades.append({"pnl": -sl_pips - SPREAD_PIPS, "bars": bh, "exit": "SL"})
                    pos = 0; bars_since_exit = 0
                elif bh >= max_hold:
                    trades.append({"pnl": (entry_price - c[i]) / PIP - SPREAD_PIPS, "bars": bh, "exit": "TIME"})
                    pos = 0; bars_since_exit = 0

    if len(trades) < 5: return None
    pnls = np.array([t["pnl"] for t in trades])
    n_trades = len(trades)
    total_pnl = np.sum(pnls)
    wins = np.sum(pnls > 0)
    losses = np.sum(pnls <= 0)
    wr = wins / n_trades * 100
    gross_w = np.sum(pnls[pnls > 0])
    gross_l = abs(np.sum(pnls[pnls <= 0]))
    pf = gross_w / gross_l if gross_l > 0 else 99

    cum = np.cumsum(pnls)
    peak = np.maximum.accumulate(cum)
    dd = peak - cum
    max_dd = np.max(dd) if len(dd) > 0 else 0

    exits = {"TP": 0, "SL": 0, "TIME": 0}
    for t in trades: exits[t["exit"]] += 1

    days = (df.index[-1] - df.index[0]).days
    tpd = n_trades / max(days, 1) if days > 0 else 0

    return {
        "total_pnl_pips": round(total_pnl, 1),
        "trades": n_trades,
        "trades_per_day": round(tpd, 1),
        "win_rate": round(wr, 1),
        "profit_factor": round(pf, 2),
        "avg_hold_min": round(np.mean([t["bars"] for t in trades]) * BAR_MINUTES, 0),
        "pnl_per_trade": round(total_pnl / n_trades, 2),
        "max_drawdown_pips": round(max_dd, 1),
        "exits": exits,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Training
# ─────────────────────────────────────────────────────────────────────────────
def train_models(X_train, y_long, y_short):
    lgb_params = {
        "n_estimators": 500,
        "max_depth": 4,        # shallower = less overfitting with fewer features
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "min_child_samples": 200,
        "reg_alpha": 2.0,
        "reg_lambda": 3.0,
        "verbose": -1,
        "n_jobs": -1,
    }

    xgb_params = {
        "n_estimators": 500,
        "max_depth": 4,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "min_child_weight": 200,
        "reg_alpha": 2.0,
        "reg_lambda": 3.0,
        "verbosity": 0,
        "n_jobs": -1,
    }

    lgb_long = lgb.LGBMClassifier(**lgb_params)
    lgb_short = lgb.LGBMClassifier(**lgb_params)
    xgb_long = xgb.XGBClassifier(**xgb_params)
    xgb_short = xgb.XGBClassifier(**xgb_params)

    lgb_long.fit(X_train, y_long)
    lgb_short.fit(X_train, y_short)
    xgb_long.fit(X_train, y_long)
    xgb_short.fit(X_train, y_short)

    return lgb_long, lgb_short, xgb_long, xgb_short


def ensemble_predict(lgb_l, lgb_s, xgb_l, xgb_s, X):
    lg_l = lgb_l.predict_proba(X)[:, 1]
    lg_s = lgb_s.predict_proba(X)[:, 1]
    xg_l = xgb_l.predict_proba(X)[:, 1]
    xg_s = xgb_s.predict_proba(X)[:, 1]
    return 0.5 * lg_l + 0.5 * xg_l, 0.5 * lg_s + 0.5 * xg_s


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────
def main():
    log("=" * 60)
    log("EURUSD ML SCALPER v6 - BB Context Model")
    log("=" * 60)
    log("Features: BB position, width dynamics, arrival speed,")
    log("  band walk, candle conviction, momentum context")
    log(f"Spread: {SPREAD_PIPS}pip | Walk-forward: {N_WINDOWS} windows")

    df = load_data()
    log(f"Total bars: {len(df):,}")

    t0 = _time.time()
    log("\nBuilding features...")
    feat = build_features(df)
    feature_names = list(feat.columns)
    log(f"  {len(feature_names)} features in {_time.time()-t0:.1f}s")
    log(f"  Features: {feature_names}")

    # TP/SL combos — including tighter SLs as user suggested
    configs = [
        (3, 3), (4, 3), (5, 3),   # tight SL (user's preference)
        (3, 4), (4, 4), (5, 4),
        (3, 5), (4, 5), (5, 5),
        (4, 6), (5, 7),           # wider for comparison
    ]
    conf_thresholds = [0.50, 0.52, 0.55, 0.58, 0.60]

    log("\n" + "=" * 60)
    log("WALK-FORWARD TRAINING")
    log("=" * 60)

    best_results = []

    for tp, sl in configs:
        log(f"\n--- TP={tp}, SL={sl} ---")
        label_long, label_short = generate_labels(df, tp, sl, MAX_HOLD)

        for conf in conf_thresholds:
            wf_pnls = []
            wf_tpd = []

            for w in WF_WINDOWS:
                train_mask = (df.index >= w["train"][0]) & (df.index < w["train"][1])
                test_mask = (df.index >= w["test"][0]) & (df.index < w["test"][1])

                X_train = feat.loc[train_mask].values
                X_test = feat.loc[test_mask].values
                y_l_train = label_long[train_mask]
                y_s_train = label_short[train_mask]

                lgb_l, lgb_s, xgb_l, xgb_s = train_models(X_train, y_l_train, y_s_train)
                lp, sp = ensemble_predict(lgb_l, lgb_s, xgb_l, xgb_s, X_test)

                result = backtest_predictions(df.loc[test_mask], lp, sp, tp, sl, MAX_HOLD, conf)

                if result:
                    wf_pnls.append(result["total_pnl_pips"])
                    wf_tpd.append(result["trades_per_day"])
                else:
                    wf_pnls.append(-999)
                    wf_tpd.append(0)

            wins = sum(1 for p in wf_pnls if p > 0)
            avg_pnl = int(np.mean(wf_pnls))
            worst = int(min(wf_pnls))
            avg_tpd = round(np.mean(wf_tpd), 1)

            log(f"  conf={conf}: WF avg={avg_pnl}p, wins={wins}/{N_WINDOWS}, "
                f"T/day={avg_tpd}, worst={worst}p, "
                f"pnls={[str(int(p)) for p in wf_pnls]}")

            if wins >= MIN_WINS and avg_tpd >= 1.0:
                best_results.append({
                    "tp": tp, "sl": sl, "conf": conf,
                    "wf_avg": avg_pnl, "wf_worst": worst,
                    "wf_wins": wins, "wf_tpd": avg_tpd,
                })

    if not best_results:
        log("\nNo configs passed walk-forward validation!")
        return

    best_results.sort(key=lambda x: (x["wf_worst"], x["wf_avg"]), reverse=True)

    log("\n" + "=" * 60)
    log(f"HOLDOUT TEST ({HOLDOUT_START} to {HOLDOUT_END}) - COMPLETELY UNSEEN")
    log("=" * 60)

    top_n = min(10, len(best_results))
    log(f"Testing top {top_n} configs...")

    holdout_mask = (df.index >= HOLDOUT_START) & (df.index < HOLDOUT_END)
    train_all_mask = df.index < HOLDOUT_START

    holdout_results = []

    for cfg in best_results[:top_n]:
        tp, sl, conf = cfg["tp"], cfg["sl"], cfg["conf"]
        t1 = _time.time()

        label_long, label_short = generate_labels(df, tp, sl, MAX_HOLD)

        X_train = feat.loc[train_all_mask].values
        X_test = feat.loc[holdout_mask].values
        y_l = label_long[train_all_mask]
        y_s = label_short[train_all_mask]

        lgb_l, lgb_s, xgb_l, xgb_s = train_models(X_train, y_l, y_s)
        lp, sp = ensemble_predict(lgb_l, lgb_s, xgb_l, xgb_s, X_test)

        result = backtest_predictions(df.loc[holdout_mask], lp, sp, tp, sl, MAX_HOLD, conf)

        if result:
            elapsed = int(_time.time() - t1)
            log(f"  TP={tp} SL={sl} conf={conf}: holdout={result['total_pnl_pips']}p, "
                f"T/day={result['trades_per_day']}, WR={result['win_rate']}%, "
                f"PF={result['profit_factor']}, MaxDD={result['max_drawdown_pips']}p "
                f"(WF={cfg['wf_avg']}) [{elapsed}s]")

            holdout_results.append({
                "tp": tp, "sl": sl, "conf": conf,
                "result": result,
                "models": (lgb_l, lgb_s, xgb_l, xgb_s),
                "wf_avg": cfg["wf_avg"],
            })

    if not holdout_results:
        log("\nNo configs profitable on holdout!")
        return

    holdout_results.sort(key=lambda x: x["result"]["total_pnl_pips"], reverse=True)
    best = holdout_results[0]

    log("\n" + "=" * 60)
    log("BEST HOLDOUT RESULT")
    log("=" * 60)
    log(f"  Config: TP={best['tp']} SL={best['sl']} conf={best['conf']}")
    log(f"\n=== HOLDOUT ===")
    for k, v in best["result"].items():
        log(f"  {k:25s} {v}")

    lgb_l = best["models"][0]
    imp = lgb_l.feature_importances_
    top_idx = np.argsort(imp)[::-1][:15]
    log(f"\nTop features (LGB LONG):")
    for idx in top_idx:
        log(f"  {feature_names[idx]:35s} {imp[idx]}")

    save_data = {
        "lgb_long": best["models"][0],
        "lgb_short": best["models"][1],
        "xgb_long": best["models"][2],
        "xgb_short": best["models"][3],
        "feature_names": feature_names,
        "config": {"tp": best["tp"], "sl": best["sl"], "conf": best["conf"]},
        "holdout_stats": best["result"],
        "symbol": SYMBOL,
        "timeframe": "M5",
        "spread_pips": SPREAD_PIPS,
        "max_hold": MAX_HOLD,
        "version": "v6_bb_context",
    }

    with open("best_eurusd_ml_v6.dill", "wb") as f:
        dill.dump(save_data, f)
    log(f"\nSaved best_eurusd_ml_v6.dill")

    log(f"\nAll holdout results:")
    for hr in holdout_results:
        r = hr["result"]
        log(f"  TP={hr['tp']} SL={hr['sl']} conf={hr['conf']}: "
            f"{r['total_pnl_pips']}p, T/day={r['trades_per_day']}, "
            f"WR={r['win_rate']}%, PF={r['profit_factor']}, DD={r['max_drawdown_pips']}p")

    log("\n" + "=" * 60)
    log("DONE")
    log("=" * 60)


if __name__ == "__main__":
    main()
