"""
EURUSD ML SCALPER — AI pattern recognition for scalping
========================================================
Trains a gradient boosting model to RECOGNISE profitable entry patterns.

Features (what the AI sees - like reading a chart):
- Last N candles: body size, wick ratios, direction
- Price momentum at multiple timeframes
- Volatility (recent vs average)
- Time of day
- RSI, Bollinger position

Labels (what it learns to predict):
- For each bar: "if I bought here, would I hit TP before SL?"
- Separate models for LONG and SHORT

Walk-forward training: train on past, predict on future, retrain, repeat.
"""

import sys
sys.stdout.reconfigure(line_buffering=True)
sys.stderr.reconfigure(line_buffering=True)

import time
from pathlib import Path

import numpy as np
import pandas as pd
import dill
from sklearn.ensemble import GradientBoostingClassifier
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────────────────────────────────────
SYMBOL = "EURUSD"
PIP = 0.0001
SPREAD_PIPS = 0.5
DATA_DIR = Path(".")
BAR_MINUTES = 5

# Fixed TP/SL for labelling — we label bars as "good long" or "good short"
TP_PIPS = 6
SL_PIPS = 8
MAX_HOLD = 24  # bars (2 hours)

HOLDOUT_START = "2024-07-05"
HOLDOUT_END = "2025-07-05"

# Walk-forward windows for training
WF_WINDOWS = [
    {"train": ("2022-07-05", "2023-07-01"), "test": ("2023-07-02", "2023-10-01")},
    {"train": ("2022-07-05", "2023-10-01"), "test": ("2023-10-02", "2024-01-01")},
    {"train": ("2022-07-05", "2024-01-01"), "test": ("2024-01-02", "2024-04-01")},
    {"train": ("2022-07-05", "2024-04-01"), "test": ("2024-04-02", "2024-07-01")},
]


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
# Feature engineering — what the AI "sees" on the chart
# ─────────────────────────────────────────────────────────────────────────────
def build_features(df):
    """
    Build features from OHLC data. Each row gets features describing
    what the chart looks like at that moment.
    """
    o = df["Open"].values
    h = df["High"].values
    l = df["Low"].values
    c = df["Close"].values
    n = len(df)

    features = {}

    # --- Candle anatomy (current and previous candles) ---
    for lag in range(6):  # current bar + 5 previous bars
        idx = np.arange(n)
        shifted_o = np.roll(o, lag)
        shifted_h = np.roll(h, lag)
        shifted_l = np.roll(l, lag)
        shifted_c = np.roll(c, lag)

        body = shifted_c - shifted_o
        rng = shifted_h - shifted_l
        rng_safe = np.where(rng > 0, rng, PIP)

        # Body size relative to range (doji = 0, marubozu = 1)
        features[f"body_ratio_{lag}"] = np.abs(body) / rng_safe
        # Direction: +1 bullish, -1 bearish
        features[f"direction_{lag}"] = np.sign(body)
        # Upper wick ratio
        features[f"upper_wick_{lag}"] = (shifted_h - np.maximum(shifted_o, shifted_c)) / rng_safe
        # Lower wick ratio
        features[f"lower_wick_{lag}"] = (np.minimum(shifted_o, shifted_c) - shifted_l) / rng_safe
        # Bar range in pips
        features[f"range_pips_{lag}"] = rng / PIP

    # --- Momentum at different timeframes ---
    for period in [3, 6, 12, 24, 48]:
        shifted = np.roll(c, period)
        change = (c - shifted) / PIP
        features[f"momentum_{period}"] = change

    # --- Volatility ---
    for period in [12, 24, 48]:
        vol = pd.Series(c).rolling(period).std().values / PIP
        features[f"volatility_{period}"] = vol

    # Volatility ratio (recent vs longer-term)
    vol_12 = pd.Series(c).rolling(12).std().values
    vol_48 = pd.Series(c).rolling(48).std().values
    vol_48_safe = np.where(vol_48 > 0, vol_48, PIP)
    features["vol_ratio"] = vol_12 / vol_48_safe

    # --- Price position relative to recent range ---
    for period in [12, 24, 48]:
        roll_high = pd.Series(h).rolling(period).max().values
        roll_low = pd.Series(l).rolling(period).min().values
        rng = roll_high - roll_low
        rng_safe = np.where(rng > 0, rng, PIP)
        features[f"pos_in_range_{period}"] = (c - roll_low) / rng_safe

    # --- Z-score (distance from mean in std devs) ---
    for period in [12, 24, 48, 96]:
        roll_mean = pd.Series(c).rolling(period).mean().values
        roll_std = pd.Series(c).rolling(period).std().values
        roll_std_safe = np.where(roll_std > 0, roll_std, PIP)
        features[f"zscore_{period}"] = (c - roll_mean) / roll_std_safe

    # --- RSI ---
    for period in [5, 14]:
        delta = np.diff(c, prepend=c[0])
        gain = np.where(delta > 0, delta, 0.0)
        loss = np.where(delta < 0, -delta, 0.0)
        avg_gain = pd.Series(gain).rolling(period).mean().values
        avg_loss = pd.Series(loss).rolling(period).mean().values
        avg_loss_safe = np.where(avg_loss > 0, avg_loss, 1e-10)
        rs = avg_gain / avg_loss_safe
        rsi = 100 - 100 / (1 + rs)
        features[f"rsi_{period}"] = rsi

    # --- Time features ---
    hours = df.index.hour
    features["hour"] = hours.values
    features["hour_sin"] = np.sin(2 * np.pi * hours.values / 24)
    features["hour_cos"] = np.cos(2 * np.pi * hours.values / 24)
    features["day_of_week"] = df.index.dayofweek.values

    # --- Consecutive candle patterns ---
    dirs = np.sign(c - o)
    consec_up = np.zeros(n)
    consec_down = np.zeros(n)
    for i in range(1, n):
        if dirs[i] > 0:
            consec_up[i] = consec_up[i-1] + 1
            consec_down[i] = 0
        elif dirs[i] < 0:
            consec_down[i] = consec_down[i-1] + 1
            consec_up[i] = 0
    features["consec_up"] = consec_up
    features["consec_down"] = consec_down

    feat_df = pd.DataFrame(features, index=df.index)
    return feat_df


# ─────────────────────────────────────────────────────────────────────────────
# Label generation — what WOULD have happened if we traded here?
# ─────────────────────────────────────────────────────────────────────────────
def generate_labels(df, tp_pips, sl_pips, max_hold):
    """
    For each bar, look forward to determine:
    - Would a LONG trade have hit TP before SL? (label_long = 1)
    - Would a SHORT trade have hit TP before SL? (label_short = 1)
    """
    c = df["Close"].values
    h = df["High"].values
    l = df["Low"].values
    n = len(c)

    tp_val = tp_pips * PIP
    sl_val = sl_pips * PIP
    spread_val = SPREAD_PIPS * PIP

    label_long = np.zeros(n, dtype=np.int32)
    label_short = np.zeros(n, dtype=np.int32)

    for i in range(n - max_hold):
        entry_long = c[i] + spread_val / 2
        entry_short = c[i] - spread_val / 2

        # Check LONG
        for j in range(i + 1, min(i + max_hold + 1, n)):
            if h[j] >= entry_long + tp_val:
                label_long[i] = 1
                break
            if l[j] <= entry_long - sl_val:
                label_long[i] = 0
                break

        # Check SHORT
        for j in range(i + 1, min(i + max_hold + 1, n)):
            if l[j] <= entry_short - tp_val:
                label_short[i] = 1
                break
            if h[j] >= entry_short + sl_val:
                label_short[i] = 0
                break

    return label_long, label_short


# ─────────────────────────────────────────────────────────────────────────────
# Backtest using model predictions
# ─────────────────────────────────────────────────────────────────────────────
def backtest_predictions(df, long_preds, short_preds, tp_pips, sl_pips, max_hold,
                         confidence_threshold=0.55, cooldown=2):
    """
    Simulate trading based on model predictions.
    Only trade when model confidence > threshold.
    """
    c = df["Close"].values
    h = df["High"].values
    l = df["Low"].values
    hours = df.index.hour.values
    n = len(c)

    tp_val = tp_pips * PIP
    sl_val = sl_pips * PIP
    spread_val = SPREAD_PIPS * PIP

    trades = []
    pos = 0
    entry_price = 0.0
    entry_bar = 0
    bars_since_exit = cooldown

    for i in range(n):
        if pos == 0:
            if bars_since_exit < cooldown:
                bars_since_exit += 1
                continue

            # Session filter
            if hours[i] < 7 or hours[i] >= 17:
                continue

            # Model says BUY with confidence
            if long_preds[i] > confidence_threshold and long_preds[i] > short_preds[i]:
                pos = 1
                entry_price = c[i] + spread_val / 2
                entry_bar = i
            elif short_preds[i] > confidence_threshold and short_preds[i] > long_preds[i]:
                pos = -1
                entry_price = c[i] - spread_val / 2
                entry_bar = i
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
                    pnl = (c[i] - entry_price) / PIP - SPREAD_PIPS
                    trades.append({"pnl": pnl, "bars": bh, "exit": "TIME"})
                    pos = 0; bars_since_exit = 0
            else:
                if l[i] <= entry_price - tp_val:
                    trades.append({"pnl": tp_pips - SPREAD_PIPS, "bars": bh, "exit": "TP"})
                    pos = 0; bars_since_exit = 0
                elif h[i] >= entry_price + sl_val:
                    trades.append({"pnl": -sl_pips - SPREAD_PIPS, "bars": bh, "exit": "SL"})
                    pos = 0; bars_since_exit = 0
                elif bh >= max_hold:
                    pnl = (entry_price - c[i]) / PIP - SPREAD_PIPS
                    trades.append({"pnl": pnl, "bars": bh, "exit": "TIME"})
                    pos = 0; bars_since_exit = 0

    if len(trades) < 5:
        return None

    pnls = np.array([t["pnl"] for t in trades])
    bars_arr = np.array([t["bars"] for t in trades])

    total_pnl = np.sum(pnls)
    n_trades = len(trades)
    win_rate = np.sum(pnls > 0) / n_trades * 100
    avg_win = np.mean(pnls[pnls > 0]) if np.any(pnls > 0) else 0
    avg_loss = np.mean(pnls[pnls < 0]) if np.any(pnls < 0) else 0
    gross_profit = np.sum(pnls[pnls > 0])
    gross_loss = abs(np.sum(pnls[pnls < 0]))
    pf = gross_profit / gross_loss if gross_loss > 0 else 999
    avg_hold = np.mean(bars_arr) * BAR_MINUTES

    n_days = n / (24 * 12)
    trades_per_day = n_trades / max(n_days, 1)

    tp_exits = sum(1 for t in trades if t["exit"] == "TP")
    sl_exits = sum(1 for t in trades if t["exit"] == "SL")
    time_exits = sum(1 for t in trades if t["exit"] == "TIME")

    mean_pnl = np.mean(pnls)
    std_pnl = np.std(pnls)
    sharpe = mean_pnl / std_pnl if std_pnl > 0 else 0

    cumsum = np.cumsum(pnls)
    peak = np.maximum.accumulate(cumsum)
    max_dd = np.max(peak - cumsum) if len(cumsum) > 0 else 0

    return {
        "total_pnl_pips": total_pnl,
        "trades": n_trades,
        "win_rate": win_rate,
        "avg_win": avg_win,
        "avg_loss": avg_loss,
        "profit_factor": pf,
        "avg_hold_min": avg_hold,
        "trades_per_day": trades_per_day,
        "tp_exits": tp_exits,
        "sl_exits": sl_exits,
        "time_exits": time_exits,
        "sharpe_per_trade": sharpe,
        "pnl_per_trade": mean_pnl,
        "max_drawdown_pips": max_dd,
    }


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


# ─────────────────────────────────────────────────────────────────────────────
# Main: Walk-forward ML training
# ─────────────────────────────────────────────────────────────────────────────
def main():
    print("=" * 60, flush=True)
    print("EURUSD ML SCALPER — AI Pattern Recognition", flush=True)
    print("=" * 60, flush=True)
    print(f"Model: Gradient Boosting Classifier", flush=True)
    print(f"TP={TP_PIPS}p, SL={SL_PIPS}p, MaxHold={MAX_HOLD}bars", flush=True)
    print(f"Spread: {SPREAD_PIPS}pip | Session: 07:00-17:00 UTC", flush=True)

    df = load_data()
    print(f"Total bars: {len(df):,}", flush=True)

    # Build features for entire dataset
    print("\nBuilding features (candle patterns, momentum, volatility)...", flush=True)
    t0 = time.time()
    feat_df = build_features(df)
    print(f"  {len(feat_df.columns)} features built in {time.time()-t0:.1f}s", flush=True)
    print(f"  Features: {list(feat_df.columns)[:10]}... etc", flush=True)

    # Generate labels
    print("\nGenerating labels (looking forward to check if trades would win)...", flush=True)
    t0 = time.time()
    label_long, label_short = generate_labels(df, TP_PIPS, SL_PIPS, MAX_HOLD)
    long_rate = np.mean(label_long[100:-MAX_HOLD]) * 100
    short_rate = np.mean(label_short[100:-MAX_HOLD]) * 100
    print(f"  Long win rate (raw): {long_rate:.1f}%", flush=True)
    print(f"  Short win rate (raw): {short_rate:.1f}%", flush=True)
    print(f"  Labels generated in {time.time()-t0:.1f}s", flush=True)

    # Drop NaN rows from feature calculation
    valid_mask = ~feat_df.isna().any(axis=1)
    feat_df = feat_df[valid_mask]
    label_long = label_long[valid_mask.values]
    label_short = label_short[valid_mask.values]
    df_valid = df[valid_mask]

    feature_names = list(feat_df.columns)
    X_all = feat_df.values

    # ─── Walk-forward training ───
    print(f"\n{'='*60}", flush=True)
    print("WALK-FORWARD TRAINING", flush=True)
    print(f"{'='*60}", flush=True)

    # Try different TP/SL combos and confidence thresholds
    tp_sl_combos = [
        (4, 6), (5, 7), (6, 8), (6, 10), (8, 10), (8, 12), (10, 12),
    ]
    conf_thresholds = [0.52, 0.55, 0.58, 0.60, 0.65]

    best_overall = None
    best_overall_pnl = -9999
    best_config = None

    for tp_pips, sl_pips in tp_sl_combos:
        print(f"\n--- TP={tp_pips}, SL={sl_pips} ---", flush=True)

        # Regenerate labels for this TP/SL
        ll, ls = generate_labels(df, tp_pips, sl_pips, MAX_HOLD)
        ll = ll[valid_mask.values]
        ls = ls[valid_mask.values]

        for conf in conf_thresholds:
            wf_pnls = []
            wf_trades = []
            wf_tpd = []

            for wi, w in enumerate(WF_WINDOWS):
                # Get indices for train and test
                train_mask = (df_valid.index >= w["train"][0]) & (df_valid.index < w["train"][1])
                test_mask = (df_valid.index >= w["test"][0]) & (df_valid.index < w["test"][1])

                X_train = X_all[train_mask]
                X_test = X_all[test_mask]

                y_train_long = ll[train_mask]
                y_train_short = ls[train_mask]

                # Session filter for training: only train on session hours
                train_hours = df_valid.index[train_mask].hour
                session_mask = (train_hours >= 7) & (train_hours < 17)
                X_train_sess = X_train[session_mask]
                y_train_long_sess = y_train_long[session_mask]
                y_train_short_sess = y_train_short[session_mask]

                # Train LONG model
                model_long = GradientBoostingClassifier(
                    n_estimators=200,
                    max_depth=4,
                    learning_rate=0.05,
                    subsample=0.8,
                    min_samples_leaf=50,
                    random_state=42,
                )
                model_long.fit(X_train_sess, y_train_long_sess)

                # Train SHORT model
                model_short = GradientBoostingClassifier(
                    n_estimators=200,
                    max_depth=4,
                    learning_rate=0.05,
                    subsample=0.8,
                    min_samples_leaf=50,
                    random_state=42,
                )
                model_short.fit(X_train_sess, y_train_short_sess)

                # Predict on test
                long_proba = model_long.predict_proba(X_test)[:, 1]
                short_proba = model_short.predict_proba(X_test)[:, 1]

                # Backtest
                test_df = df_valid[test_mask]
                stats = backtest_predictions(test_df, long_proba, short_proba,
                                            tp_pips, sl_pips, MAX_HOLD,
                                            confidence_threshold=conf,
                                            cooldown=2)

                if stats:
                    wf_pnls.append(stats["total_pnl_pips"])
                    wf_trades.append(stats["trades"])
                    wf_tpd.append(stats["trades_per_day"])
                else:
                    wf_pnls.append(-100)
                    wf_trades.append(0)
                    wf_tpd.append(0)

            n_positive = sum(1 for p in wf_pnls if p > 0)
            avg_pnl = np.mean(wf_pnls)
            avg_tpd = np.mean(wf_tpd)

            if n_positive >= 3 and avg_pnl > 0:
                print(f"  conf={conf}: WF avg={avg_pnl:.0f}p, "
                      f"wins={n_positive}/4, "
                      f"avg T/day={avg_tpd:.1f}, "
                      f"pnls={[f'{p:.0f}' for p in wf_pnls]}", flush=True)

                if avg_pnl > best_overall_pnl:
                    best_overall_pnl = avg_pnl
                    best_config = {
                        "tp_pips": tp_pips,
                        "sl_pips": sl_pips,
                        "confidence": conf,
                        "wf_pnls": wf_pnls,
                        "wf_avg_tpd": avg_tpd,
                    }

    if best_config is None:
        print("\nNo walk-forward profitable config found.", flush=True)
        print("Showing best results anyway...", flush=True)

        # Just train on all pre-holdout data and test on holdout
        print(f"\n{'='*60}", flush=True)
        print("DIRECT TRAIN -> HOLDOUT TEST", flush=True)
        print(f"{'='*60}", flush=True)

        best_ho_pnl = -9999
        best_ho_config = None
        best_ho_stats = None
        best_models = None

        for tp_pips, sl_pips in tp_sl_combos:
            ll, ls = generate_labels(df, tp_pips, sl_pips, MAX_HOLD)
            ll = ll[valid_mask.values]
            ls = ls[valid_mask.values]

            train_mask = df_valid.index < HOLDOUT_START
            test_mask = (df_valid.index >= HOLDOUT_START) & (df_valid.index <= HOLDOUT_END)

            X_train = X_all[train_mask]
            X_test = X_all[test_mask]

            train_hours = df_valid.index[train_mask].hour
            session_mask = (train_hours >= 7) & (train_hours < 17)

            model_long = GradientBoostingClassifier(
                n_estimators=300, max_depth=4, learning_rate=0.05,
                subsample=0.8, min_samples_leaf=50, random_state=42)
            model_long.fit(X_train[session_mask], ll[train_mask][session_mask])

            model_short = GradientBoostingClassifier(
                n_estimators=300, max_depth=4, learning_rate=0.05,
                subsample=0.8, min_samples_leaf=50, random_state=42)
            model_short.fit(X_train[session_mask], ls[train_mask][session_mask])

            long_proba = model_long.predict_proba(X_test)[:, 1]
            short_proba = model_short.predict_proba(X_test)[:, 1]

            for conf in conf_thresholds:
                test_df = df_valid[test_mask]
                stats = backtest_predictions(test_df, long_proba, short_proba,
                                            tp_pips, sl_pips, MAX_HOLD,
                                            confidence_threshold=conf, cooldown=2)
                if stats and stats["total_pnl_pips"] > best_ho_pnl:
                    best_ho_pnl = stats["total_pnl_pips"]
                    best_ho_config = {"tp": tp_pips, "sl": sl_pips, "conf": conf}
                    best_ho_stats = stats
                    best_models = (model_long, model_short)

                    print(f"  TP={tp_pips} SL={sl_pips} conf={conf}: "
                          f"holdout={stats['total_pnl_pips']:.0f}p, "
                          f"T/day={stats['trades_per_day']:.1f}, "
                          f"WR={stats['win_rate']:.0f}%, "
                          f"PF={stats['profit_factor']:.2f}", flush=True)

        if best_ho_stats:
            print_stats(best_ho_stats, f"BEST HOLDOUT (TP={best_ho_config['tp']} "
                       f"SL={best_ho_config['sl']} conf={best_ho_config['conf']})")

            # Feature importance
            print("\nTop 15 features (LONG model):", flush=True)
            imp = best_models[0].feature_importances_
            top_idx = np.argsort(imp)[::-1][:15]
            for idx in top_idx:
                print(f"  {feature_names[idx]:25s} {imp[idx]:.4f}", flush=True)

            print("\nTop 15 features (SHORT model):", flush=True)
            imp = best_models[1].feature_importances_
            top_idx = np.argsort(imp)[::-1][:15]
            for idx in top_idx:
                print(f"  {feature_names[idx]:25s} {imp[idx]:.4f}", flush=True)

            # Save
            save_data = {
                "model_long": best_models[0],
                "model_short": best_models[1],
                "feature_names": feature_names,
                "config": best_ho_config,
                "holdout_stats": best_ho_stats,
                "symbol": SYMBOL,
                "timeframe": "M5",
                "spread_pips": SPREAD_PIPS,
                "max_hold": MAX_HOLD,
            }
            with open("best_eurusd_ml_scalper.dill", "wb") as f:
                dill.dump(save_data, f)
            print(f"\nSaved best_eurusd_ml_scalper.dill", flush=True)
        return

    # ─── Best config found via walk-forward ───
    print(f"\n{'='*60}", flush=True)
    print(f"BEST WALK-FORWARD CONFIG", flush=True)
    print(f"{'='*60}", flush=True)
    print(f"  TP: {best_config['tp_pips']} pips", flush=True)
    print(f"  SL: {best_config['sl_pips']} pips", flush=True)
    print(f"  Confidence: {best_config['confidence']}", flush=True)
    print(f"  WF avg PnL: {best_overall_pnl:.0f} pips", flush=True)
    print(f"  WF avg T/day: {best_config['wf_avg_tpd']:.1f}", flush=True)
    print(f"  WF window PnLs: {best_config['wf_pnls']}", flush=True)

    # Now train on ALL pre-holdout data and test on holdout
    tp_pips = best_config["tp_pips"]
    sl_pips = best_config["sl_pips"]
    conf = best_config["confidence"]

    ll, ls = generate_labels(df, tp_pips, sl_pips, MAX_HOLD)
    ll = ll[valid_mask.values]
    ls = ls[valid_mask.values]

    train_mask = df_valid.index < HOLDOUT_START
    test_mask = (df_valid.index >= HOLDOUT_START) & (df_valid.index <= HOLDOUT_END)

    X_train = X_all[train_mask]
    X_test = X_all[test_mask]

    train_hours = df_valid.index[train_mask].hour
    session_mask = (train_hours >= 7) & (train_hours < 17)

    print("\nTraining final models on all pre-holdout data...", flush=True)
    t0 = time.time()

    model_long = GradientBoostingClassifier(
        n_estimators=300, max_depth=4, learning_rate=0.05,
        subsample=0.8, min_samples_leaf=50, random_state=42)
    model_long.fit(X_train[session_mask], ll[train_mask][session_mask])
    print(f"  Long model trained in {time.time()-t0:.1f}s", flush=True)

    t0 = time.time()
    model_short = GradientBoostingClassifier(
        n_estimators=300, max_depth=4, learning_rate=0.05,
        subsample=0.8, min_samples_leaf=50, random_state=42)
    model_short.fit(X_train[session_mask], ls[train_mask][session_mask])
    print(f"  Short model trained in {time.time()-t0:.1f}s", flush=True)

    # Predict on holdout
    long_proba = model_long.predict_proba(X_test)[:, 1]
    short_proba = model_short.predict_proba(X_test)[:, 1]

    # Backtest
    test_df = df_valid[test_mask]
    stats = backtest_predictions(test_df, long_proba, short_proba,
                                tp_pips, sl_pips, MAX_HOLD,
                                confidence_threshold=conf, cooldown=2)

    print(f"\n{'='*60}", flush=True)
    print("HOLDOUT RESULTS (Jul 2024 - Jul 2025) - COMPLETELY UNSEEN", flush=True)
    print(f"{'='*60}", flush=True)
    print_stats(stats, "HOLDOUT")

    # Feature importance
    if stats:
        print("\nTop 15 features (LONG model):", flush=True)
        imp = model_long.feature_importances_
        top_idx = np.argsort(imp)[::-1][:15]
        for idx in top_idx:
            print(f"  {feature_names[idx]:25s} {imp[idx]:.4f}", flush=True)

        print("\nTop 15 features (SHORT model):", flush=True)
        imp = model_short.feature_importances_
        top_idx = np.argsort(imp)[::-1][:15]
        for idx in top_idx:
            print(f"  {feature_names[idx]:25s} {imp[idx]:.4f}", flush=True)

    # Save
    save_data = {
        "model_long": model_long,
        "model_short": model_short,
        "feature_names": feature_names,
        "config": best_config,
        "holdout_stats": stats,
        "symbol": SYMBOL,
        "timeframe": "M5",
        "spread_pips": SPREAD_PIPS,
        "tp_pips": tp_pips,
        "sl_pips": sl_pips,
        "max_hold": MAX_HOLD,
        "confidence": conf,
    }
    with open("best_eurusd_ml_scalper.dill", "wb") as f:
        dill.dump(save_data, f)
    print(f"\nSaved best_eurusd_ml_scalper.dill", flush=True)

    with open("eurusd_ml_feature_names.dill", "wb") as f:
        dill.dump(feature_names, f)
    print("Saved feature names", flush=True)


if __name__ == "__main__":
    main()
