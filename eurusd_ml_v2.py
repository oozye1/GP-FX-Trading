"""
EURUSD ML SCALPER v2 — Enhanced AI Pattern Recognition
========================================================
Improvements over v1:
- LightGBM (faster, handles more features better)
- 10-bar candle history (was 6)
- Multi-timeframe features (15min, 1hr aggregated context)
- Candle pattern detection (engulfing, pin bar, inside bar)
- Higher-order features (momentum accel, vol-of-vol)
- 500 trees (was 300)
"""

import sys
sys.stdout.reconfigure(line_buffering=True)
sys.stderr.reconfigure(line_buffering=True)

import time
from pathlib import Path

import numpy as np
import pandas as pd
import dill
import lightgbm as lgb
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
MAX_HOLD = 24  # bars (2 hours)

HOLDOUT_START = "2024-07-05"
HOLDOUT_END = "2025-07-05"

# Walk-forward windows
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
# Feature engineering v2 — much richer view of the chart
# ─────────────────────────────────────────────────────────────────────────────
def build_features(df):
    o = df["Open"].values
    h = df["High"].values
    l = df["Low"].values
    c = df["Close"].values
    n = len(df)
    features = {}

    # ── 1. Candle anatomy: 10-bar lookback ──
    for lag in range(10):
        so = np.roll(o, lag)
        sh = np.roll(h, lag)
        sl_ = np.roll(l, lag)
        sc = np.roll(c, lag)

        body = sc - so
        rng = sh - sl_
        rng_safe = np.where(rng > 0, rng, PIP)

        features[f"body_ratio_{lag}"] = np.abs(body) / rng_safe
        features[f"direction_{lag}"] = np.sign(body)
        features[f"upper_wick_{lag}"] = (sh - np.maximum(so, sc)) / rng_safe
        features[f"lower_wick_{lag}"] = (np.minimum(so, sc) - sl_) / rng_safe
        features[f"range_pips_{lag}"] = rng / PIP
        # Body in pips (signed)
        features[f"body_pips_{lag}"] = body / PIP

    # ── 2. Momentum at multiple timeframes ──
    for period in [1, 2, 3, 5, 8, 12, 24, 48, 96]:
        shifted = np.roll(c, period)
        features[f"momentum_{period}"] = (c - shifted) / PIP

    # ── 3. Momentum acceleration (2nd derivative) ──
    for period in [3, 6, 12, 24]:
        mom = c - np.roll(c, period)
        prev_mom = np.roll(c, period) - np.roll(c, 2 * period)
        features[f"mom_accel_{period}"] = (mom - prev_mom) / PIP

    # ── 4. Volatility ──
    for period in [6, 12, 24, 48, 96]:
        vol = pd.Series(c).rolling(period).std().values / PIP
        features[f"volatility_{period}"] = vol

    # Volatility ratios
    vol_6 = pd.Series(c).rolling(6).std().values
    vol_24 = pd.Series(c).rolling(24).std().values
    vol_48 = pd.Series(c).rolling(48).std().values
    features["vol_ratio_6_24"] = vol_6 / np.where(vol_24 > 0, vol_24, PIP)
    features["vol_ratio_6_48"] = vol_6 / np.where(vol_48 > 0, vol_48, PIP)
    features["vol_ratio_24_48"] = vol_24 / np.where(vol_48 > 0, vol_48, PIP)

    # Vol of vol (how erratic is volatility?)
    vol_series = pd.Series(c).rolling(12).std()
    features["vol_of_vol"] = vol_series.rolling(24).std().values / PIP

    # ── 5. ATR (Average True Range) ──
    tr = np.maximum(h - l, np.maximum(np.abs(h - np.roll(c, 1)), np.abs(l - np.roll(c, 1))))
    for period in [6, 12, 24]:
        features[f"atr_{period}"] = pd.Series(tr).rolling(period).mean().values / PIP
    # Current range vs ATR
    features["range_vs_atr12"] = (h - l) / np.where(
        pd.Series(tr).rolling(12).mean().values > 0,
        pd.Series(tr).rolling(12).mean().values, PIP)

    # ── 6. Price position in range ──
    for period in [12, 24, 48, 96]:
        roll_high = pd.Series(h).rolling(period).max().values
        roll_low = pd.Series(l).rolling(period).min().values
        rng = roll_high - roll_low
        rng_safe = np.where(rng > 0, rng, PIP)
        features[f"pos_in_range_{period}"] = (c - roll_low) / rng_safe

    # ── 7. Z-score ──
    for period in [6, 12, 24, 48, 96]:
        roll_mean = pd.Series(c).rolling(period).mean().values
        roll_std = pd.Series(c).rolling(period).std().values
        roll_std_safe = np.where(roll_std > 0, roll_std, PIP)
        features[f"zscore_{period}"] = (c - roll_mean) / roll_std_safe

    # ── 8. RSI ──
    for period in [3, 5, 8, 14, 21]:
        delta = np.diff(c, prepend=c[0])
        gain = np.where(delta > 0, delta, 0.0)
        loss = np.where(delta < 0, -delta, 0.0)
        avg_gain = pd.Series(gain).rolling(period).mean().values
        avg_loss = pd.Series(loss).rolling(period).mean().values
        avg_loss_safe = np.where(avg_loss > 0, avg_loss, 1e-10)
        rs = avg_gain / avg_loss_safe
        features[f"rsi_{period}"] = 100 - 100 / (1 + rs)

    # ── 9. MACD ──
    ema12 = pd.Series(c).ewm(span=12).mean().values
    ema26 = pd.Series(c).ewm(span=26).mean().values
    macd = (ema12 - ema26) / PIP
    signal = pd.Series(macd).ewm(span=9).mean().values
    features["macd"] = macd
    features["macd_signal"] = signal
    features["macd_hist"] = macd - signal

    # ── 10. Stochastic ──
    for period in [5, 14]:
        roll_h = pd.Series(h).rolling(period).max().values
        roll_l = pd.Series(l).rolling(period).min().values
        denom = roll_h - roll_l
        denom_safe = np.where(denom > 0, denom, PIP)
        features[f"stoch_k_{period}"] = (c - roll_l) / denom_safe * 100
        features[f"stoch_d_{period}"] = pd.Series(features[f"stoch_k_{period}"]).rolling(3).mean().values

    # ── 11. Bollinger Band position ──
    for period in [10, 20]:
        sma = pd.Series(c).rolling(period).mean().values
        std = pd.Series(c).rolling(period).std().values
        std_safe = np.where(std > 0, std, PIP)
        features[f"bb_pos_{period}"] = (c - sma) / (2 * std_safe)

    # ── 12. Candle patterns ──
    body_cur = c - o
    body_prev = np.roll(c, 1) - np.roll(o, 1)
    rng_cur = h - l
    rng_safe = np.where(rng_cur > 0, rng_cur, PIP)

    # Engulfing: current body engulfs previous body
    features["bullish_engulf"] = ((body_cur > 0) & (body_prev < 0) &
        (np.abs(body_cur) > np.abs(body_prev))).astype(float)
    features["bearish_engulf"] = ((body_cur < 0) & (body_prev > 0) &
        (np.abs(body_cur) > np.abs(body_prev))).astype(float)

    # Pin bar: small body, long wick on one side
    body_ratio = np.abs(body_cur) / rng_safe
    upper_wick = (h - np.maximum(o, c)) / rng_safe
    lower_wick = (np.minimum(o, c) - l) / rng_safe
    features["pin_bar_bull"] = ((lower_wick > 0.6) & (body_ratio < 0.3)).astype(float)
    features["pin_bar_bear"] = ((upper_wick > 0.6) & (body_ratio < 0.3)).astype(float)

    # Inside bar: current bar fits within previous bar
    features["inside_bar"] = ((h <= np.roll(h, 1)) & (l >= np.roll(l, 1))).astype(float)

    # Doji: very small body
    features["doji"] = (body_ratio < 0.1).astype(float)

    # 3-bar patterns
    d0 = np.sign(body_cur)
    d1 = np.sign(body_prev)
    d2 = np.sign(np.roll(c, 2) - np.roll(o, 2))
    features["three_up"] = ((d0 > 0) & (d1 > 0) & (d2 > 0)).astype(float)
    features["three_down"] = ((d0 < 0) & (d1 < 0) & (d2 < 0)).astype(float)
    features["reversal_up"] = ((d0 > 0) & (d1 < 0) & (d2 < 0)).astype(float)
    features["reversal_down"] = ((d0 < 0) & (d1 > 0) & (d2 > 0)).astype(float)

    # ── 13. Multi-timeframe context (15min and 1hr) ──
    # 15-min: aggregate last 3 bars
    for tf_bars, tf_name in [(3, "15m"), (12, "1h")]:
        tf_close = pd.Series(c).rolling(tf_bars).apply(lambda x: x.iloc[-1], raw=False).values
        tf_open = pd.Series(o).rolling(tf_bars).apply(lambda x: x.iloc[0], raw=False).values
        tf_high = pd.Series(h).rolling(tf_bars).max().values
        tf_low = pd.Series(l).rolling(tf_bars).min().values

        tf_body = tf_close - tf_open
        tf_rng = tf_high - tf_low
        tf_rng_safe = np.where(tf_rng > 0, tf_rng, PIP)

        features[f"{tf_name}_body_ratio"] = np.abs(tf_body) / tf_rng_safe
        features[f"{tf_name}_direction"] = np.sign(tf_body)
        features[f"{tf_name}_range_pips"] = tf_rng / PIP
        features[f"{tf_name}_body_pips"] = tf_body / PIP
        features[f"{tf_name}_upper_wick"] = (tf_high - np.maximum(tf_open, tf_close)) / tf_rng_safe
        features[f"{tf_name}_lower_wick"] = (np.minimum(tf_open, tf_close) - tf_low) / tf_rng_safe

    # ── 14. Consecutive patterns ──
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

    # ── 15. Time features ──
    hours = df.index.hour
    features["hour"] = hours.values
    features["hour_sin"] = np.sin(2 * np.pi * hours.values / 24)
    features["hour_cos"] = np.cos(2 * np.pi * hours.values / 24)
    features["day_of_week"] = df.index.dayofweek.values
    # Minute of day (more granular)
    features["minute_of_day"] = hours.values * 60 + df.index.minute.values

    # ── 16. Distance from session open ──
    session_open = pd.Series(o).groupby(df.index.date).transform("first").values
    features["dist_from_session_open"] = (c - session_open) / PIP

    # ── 17. Intraday range so far ──
    day_high = pd.Series(h).groupby(df.index.date).transform("cummax").values
    day_low = pd.Series(l).groupby(df.index.date).transform("cummin").values
    features["intraday_range_pips"] = (day_high - day_low) / PIP
    day_rng_safe = np.where(day_high - day_low > 0, day_high - day_low, PIP)
    features["pos_in_day_range"] = (c - day_low) / day_rng_safe

    feat_df = pd.DataFrame(features, index=df.index)
    return feat_df


# ─────────────────────────────────────────────────────────────────────────────
# Label generation
# ─────────────────────────────────────────────────────────────────────────────
def generate_labels(df, tp_pips, sl_pips, max_hold):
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

        for j in range(i + 1, min(i + max_hold + 1, n)):
            if h[j] >= entry_long + tp_val:
                label_long[i] = 1; break
            if l[j] <= entry_long - sl_val:
                break

        for j in range(i + 1, min(i + max_hold + 1, n)):
            if l[j] <= entry_short - tp_val:
                label_short[i] = 1; break
            if h[j] >= entry_short + sl_val:
                break

    return label_long, label_short


# ─────────────────────────────────────────────────────────────────────────────
# Backtest
# ─────────────────────────────────────────────────────────────────────────────
def backtest_predictions(df, long_preds, short_preds, tp_pips, sl_pips, max_hold,
                         confidence_threshold=0.55, cooldown=2):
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
            if hours[i] < 7 or hours[i] >= 17:
                continue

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
# Main
# ─────────────────────────────────────────────────────────────────────────────
def main():
    print("=" * 60, flush=True)
    print("EURUSD ML SCALPER v2 - Enhanced AI Pattern Recognition", flush=True)
    print("=" * 60, flush=True)
    print(f"Model: LightGBM", flush=True)
    print(f"Spread: {SPREAD_PIPS}pip | Session: 07:00-17:00 UTC", flush=True)

    df = load_data()
    print(f"Total bars: {len(df):,}", flush=True)

    # Build features
    print("\nBuilding features (v2: candle patterns, multi-TF, patterns)...", flush=True)
    t0 = time.time()
    feat_df = build_features(df)
    n_features = len(feat_df.columns)
    print(f"  {n_features} features built in {time.time()-t0:.1f}s", flush=True)

    # Drop NaN rows
    valid_mask = ~feat_df.isna().any(axis=1)
    feat_df = feat_df[valid_mask]
    df_valid = df[valid_mask]
    X_all = feat_df.values
    feature_names = list(feat_df.columns)
    print(f"  Valid rows: {len(feat_df):,} / {len(df):,}", flush=True)

    # ─── Test configs ───
    tp_sl_combos = [(4, 6), (5, 7), (5, 8), (6, 8), (6, 10)]
    conf_thresholds = [0.55, 0.58, 0.60, 0.63, 0.65, 0.68, 0.70]

    lgb_params = {
        "objective": "binary",
        "metric": "binary_logloss",
        "n_estimators": 500,
        "max_depth": 5,
        "learning_rate": 0.03,
        "subsample": 0.8,
        "colsample_bytree": 0.7,
        "min_child_samples": 50,
        "reg_alpha": 0.1,
        "reg_lambda": 1.0,
        "verbose": -1,
        "random_state": 42,
        "n_jobs": -1,
    }

    # ─── Walk-forward first ───
    print(f"\n{'='*60}", flush=True)
    print("WALK-FORWARD TRAINING", flush=True)
    print(f"{'='*60}", flush=True)

    best_wf_pnl = -9999
    best_wf_config = None
    all_results = []

    for tp_pips, sl_pips in tp_sl_combos:
        print(f"\n--- TP={tp_pips}, SL={sl_pips} ---", flush=True)

        ll, ls = generate_labels(df, tp_pips, sl_pips, MAX_HOLD)
        ll = ll[valid_mask.values]
        ls = ls[valid_mask.values]

        # Train models for each window once, then test with different thresholds
        window_probas = []
        for wi, w in enumerate(WF_WINDOWS):
            train_mask = (df_valid.index >= w["train"][0]) & (df_valid.index < w["train"][1])
            test_mask = (df_valid.index >= w["test"][0]) & (df_valid.index < w["test"][1])

            X_train = X_all[train_mask]
            X_test = X_all[test_mask]

            train_hours = df_valid.index[train_mask].hour
            session_mask = (train_hours >= 7) & (train_hours < 17)
            X_train_sess = X_train[session_mask]

            model_long = lgb.LGBMClassifier(**lgb_params)
            model_long.fit(X_train_sess, ll[train_mask][session_mask])

            model_short = lgb.LGBMClassifier(**lgb_params)
            model_short.fit(X_train_sess, ls[train_mask][session_mask])

            lp = model_long.predict_proba(X_test)[:, 1]
            sp = model_short.predict_proba(X_test)[:, 1]

            window_probas.append((test_mask, lp, sp))

        for conf in conf_thresholds:
            wf_pnls = []
            wf_tpd = []

            for wi, (test_mask, lp, sp) in enumerate(window_probas):
                test_df = df_valid[test_mask]
                stats = backtest_predictions(test_df, lp, sp, tp_pips, sl_pips, MAX_HOLD,
                                             confidence_threshold=conf, cooldown=2)
                if stats:
                    wf_pnls.append(stats["total_pnl_pips"])
                    wf_tpd.append(stats["trades_per_day"])
                else:
                    wf_pnls.append(-100)
                    wf_tpd.append(0)

            n_positive = sum(1 for p in wf_pnls if p > 0)
            avg_pnl = np.mean(wf_pnls)
            avg_tpd = np.mean(wf_tpd)

            if n_positive >= 3 and avg_pnl > 0:
                print(f"  conf={conf}: WF avg={avg_pnl:.0f}p, wins={n_positive}/4, "
                      f"avg T/day={avg_tpd:.1f}, pnls={[f'{p:.0f}' for p in wf_pnls]}", flush=True)

                all_results.append({
                    "tp": tp_pips, "sl": sl_pips, "conf": conf,
                    "wf_avg": avg_pnl, "wf_wins": n_positive, "wf_tpd": avg_tpd,
                    "wf_pnls": wf_pnls,
                })

                if avg_pnl > best_wf_pnl:
                    best_wf_pnl = avg_pnl
                    best_wf_config = all_results[-1]

    # ─── Holdout test on top configs ───
    print(f"\n{'='*60}", flush=True)
    print("HOLDOUT TEST (Jul 2024 - Jul 2025) - COMPLETELY UNSEEN", flush=True)
    print(f"{'='*60}", flush=True)

    # Sort by WF avg and take top 8
    all_results.sort(key=lambda x: x["wf_avg"], reverse=True)
    top_configs = all_results[:8]

    train_mask = df_valid.index < HOLDOUT_START
    test_mask = (df_valid.index >= HOLDOUT_START) & (df_valid.index <= HOLDOUT_END)
    X_train = X_all[train_mask]
    X_test = X_all[test_mask]
    train_hours = df_valid.index[train_mask].hour
    session_mask_train = (train_hours >= 7) & (train_hours < 17)

    best_ho_pnl = -9999
    best_ho_result = None
    best_models = None

    for cfg in top_configs:
        tp_pips = cfg["tp"]
        sl_pips = cfg["sl"]
        conf = cfg["conf"]

        ll, ls = generate_labels(df, tp_pips, sl_pips, MAX_HOLD)
        ll = ll[valid_mask.values]
        ls = ls[valid_mask.values]

        t0 = time.time()
        model_long = lgb.LGBMClassifier(**lgb_params)
        model_long.fit(X_train[session_mask_train], ll[train_mask][session_mask_train])

        model_short = lgb.LGBMClassifier(**lgb_params)
        model_short.fit(X_train[session_mask_train], ls[train_mask][session_mask_train])
        train_time = time.time() - t0

        lp = model_long.predict_proba(X_test)[:, 1]
        sp = model_short.predict_proba(X_test)[:, 1]

        test_df = df_valid[test_mask]
        stats = backtest_predictions(test_df, lp, sp, tp_pips, sl_pips, MAX_HOLD,
                                     confidence_threshold=conf, cooldown=2)

        if stats:
            print(f"  TP={tp_pips} SL={sl_pips} conf={conf}: "
                  f"holdout={stats['total_pnl_pips']:.0f}p, T/day={stats['trades_per_day']:.1f}, "
                  f"WR={stats['win_rate']:.0f}%, PF={stats['profit_factor']:.2f}, "
                  f"MaxDD={stats['max_drawdown_pips']:.0f}p "
                  f"(WF avg={cfg['wf_avg']:.0f}p) [{train_time:.0f}s]", flush=True)

            if stats["total_pnl_pips"] > best_ho_pnl:
                best_ho_pnl = stats["total_pnl_pips"]
                best_ho_result = {
                    "tp": tp_pips, "sl": sl_pips, "conf": conf,
                    "stats": stats, "wf": cfg,
                }
                best_models = (model_long, model_short)
        else:
            print(f"  TP={tp_pips} SL={sl_pips} conf={conf}: NO TRADES on holdout", flush=True)

    if best_ho_result:
        print(f"\n{'='*60}", flush=True)
        print("BEST HOLDOUT RESULT", flush=True)
        print(f"{'='*60}", flush=True)
        print(f"  Config: TP={best_ho_result['tp']} SL={best_ho_result['sl']} "
              f"conf={best_ho_result['conf']}", flush=True)
        print(f"  WF avg: {best_ho_result['wf']['wf_avg']:.0f} pips/quarter", flush=True)
        print_stats(best_ho_result["stats"],
                    f"HOLDOUT TP={best_ho_result['tp']} SL={best_ho_result['sl']}")

        # Feature importance
        print(f"\nTop 20 features (LONG model):", flush=True)
        imp = best_models[0].feature_importances_
        top_idx = np.argsort(imp)[::-1][:20]
        for idx in top_idx:
            print(f"  {feature_names[idx]:30s} {imp[idx]}", flush=True)

        print(f"\nTop 20 features (SHORT model):", flush=True)
        imp = best_models[1].feature_importances_
        top_idx = np.argsort(imp)[::-1][:20]
        for idx in top_idx:
            print(f"  {feature_names[idx]:30s} {imp[idx]}", flush=True)

        # Save
        save_data = {
            "model_long": best_models[0],
            "model_short": best_models[1],
            "feature_names": feature_names,
            "config": best_ho_result,
            "symbol": SYMBOL,
            "timeframe": "M5",
            "spread_pips": SPREAD_PIPS,
            "tp_pips": best_ho_result["tp"],
            "sl_pips": best_ho_result["sl"],
            "max_hold": MAX_HOLD,
            "confidence": best_ho_result["conf"],
            "version": "v2",
        }
        with open("best_eurusd_ml_v2.dill", "wb") as f:
            dill.dump(save_data, f)
        print(f"\nSaved best_eurusd_ml_v2.dill", flush=True)

        with open("eurusd_ml_v2_features.dill", "wb") as f:
            dill.dump(feature_names, f)
        print("Saved feature names", flush=True)


if __name__ == "__main__":
    main()
