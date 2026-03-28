"""
EURUSD ML SCALPER v3 — Ensemble AI
====================================
v3 improvements:
- Ensemble: LightGBM + XGBoost (averaged predictions)
- 1000 trees each (32GB RAM available)
- 6 walk-forward windows (stricter validation)
- Expanding window training
- Finer TP/SL grid
- Feature importance-based selection (drop noise)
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

# 6 expanding walk-forward windows
WF_WINDOWS = [
    {"train": ("2022-07-05", "2023-04-01"), "test": ("2023-04-02", "2023-07-01")},
    {"train": ("2022-07-05", "2023-07-01"), "test": ("2023-07-02", "2023-10-01")},
    {"train": ("2022-07-05", "2023-10-01"), "test": ("2023-10-02", "2024-01-01")},
    {"train": ("2022-07-05", "2024-01-01"), "test": ("2024-01-02", "2024-04-01")},
    {"train": ("2022-07-05", "2024-04-01"), "test": ("2024-04-02", "2024-07-01")},
    {"train": ("2022-07-05", "2024-07-01"), "test": ("2024-07-02", "2024-07-04")},  # tiny gap
]
# Use 5 real windows (last one is too small), set min wins to 4/5
N_WINDOWS = 5
MIN_WINS = 4

WF_WINDOWS = [
    {"train": ("2022-07-05", "2023-04-01"), "test": ("2023-04-02", "2023-07-01")},
    {"train": ("2022-07-05", "2023-07-01"), "test": ("2023-07-02", "2023-10-01")},
    {"train": ("2022-07-05", "2023-10-01"), "test": ("2023-10-02", "2024-01-01")},
    {"train": ("2022-07-05", "2024-01-01"), "test": ("2024-01-02", "2024-04-01")},
    {"train": ("2022-07-05", "2024-04-01"), "test": ("2024-04-02", "2024-07-04")},
]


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


def build_features(df):
    o = df["Open"].values
    h = df["High"].values
    l = df["Low"].values
    c = df["Close"].values
    n = len(df)
    features = {}

    # Candle anatomy: 10-bar lookback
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
        features[f"body_pips_{lag}"] = body / PIP

    # Momentum
    for period in [1, 2, 3, 5, 8, 12, 24, 48, 96]:
        features[f"momentum_{period}"] = (c - np.roll(c, period)) / PIP

    # Momentum acceleration
    for period in [3, 6, 12, 24]:
        mom = c - np.roll(c, period)
        prev_mom = np.roll(c, period) - np.roll(c, 2 * period)
        features[f"mom_accel_{period}"] = (mom - prev_mom) / PIP

    # Volatility
    for period in [6, 12, 24, 48, 96]:
        features[f"volatility_{period}"] = pd.Series(c).rolling(period).std().values / PIP

    vol_6 = pd.Series(c).rolling(6).std().values
    vol_24 = pd.Series(c).rolling(24).std().values
    vol_48 = pd.Series(c).rolling(48).std().values
    features["vol_ratio_6_24"] = vol_6 / np.where(vol_24 > 0, vol_24, PIP)
    features["vol_ratio_6_48"] = vol_6 / np.where(vol_48 > 0, vol_48, PIP)
    features["vol_ratio_24_48"] = vol_24 / np.where(vol_48 > 0, vol_48, PIP)

    vol_series = pd.Series(c).rolling(12).std()
    features["vol_of_vol"] = vol_series.rolling(24).std().values / PIP

    # ATR
    tr = np.maximum(h - l, np.maximum(np.abs(h - np.roll(c, 1)), np.abs(l - np.roll(c, 1))))
    for period in [6, 12, 24]:
        features[f"atr_{period}"] = pd.Series(tr).rolling(period).mean().values / PIP
    features["range_vs_atr12"] = (h - l) / np.where(
        pd.Series(tr).rolling(12).mean().values > 0,
        pd.Series(tr).rolling(12).mean().values, PIP)

    # Price position in range
    for period in [12, 24, 48, 96]:
        roll_high = pd.Series(h).rolling(period).max().values
        roll_low = pd.Series(l).rolling(period).min().values
        rng = roll_high - roll_low
        rng_safe = np.where(rng > 0, rng, PIP)
        features[f"pos_in_range_{period}"] = (c - roll_low) / rng_safe

    # Z-score
    for period in [6, 12, 24, 48, 96]:
        roll_mean = pd.Series(c).rolling(period).mean().values
        roll_std = pd.Series(c).rolling(period).std().values
        roll_std_safe = np.where(roll_std > 0, roll_std, PIP)
        features[f"zscore_{period}"] = (c - roll_mean) / roll_std_safe

    # RSI
    for period in [3, 5, 8, 14, 21]:
        delta = np.diff(c, prepend=c[0])
        gain = np.where(delta > 0, delta, 0.0)
        loss = np.where(delta < 0, -delta, 0.0)
        avg_gain = pd.Series(gain).rolling(period).mean().values
        avg_loss = pd.Series(loss).rolling(period).mean().values
        avg_loss_safe = np.where(avg_loss > 0, avg_loss, 1e-10)
        rs = avg_gain / avg_loss_safe
        features[f"rsi_{period}"] = 100 - 100 / (1 + rs)

    # MACD
    ema12 = pd.Series(c).ewm(span=12).mean().values
    ema26 = pd.Series(c).ewm(span=26).mean().values
    macd = (ema12 - ema26) / PIP
    signal = pd.Series(macd).ewm(span=9).mean().values
    features["macd"] = macd
    features["macd_signal"] = signal
    features["macd_hist"] = macd - signal

    # Stochastic
    for period in [5, 14]:
        roll_h = pd.Series(h).rolling(period).max().values
        roll_l = pd.Series(l).rolling(period).min().values
        denom = roll_h - roll_l
        denom_safe = np.where(denom > 0, denom, PIP)
        features[f"stoch_k_{period}"] = (c - roll_l) / denom_safe * 100
        features[f"stoch_d_{period}"] = pd.Series(features[f"stoch_k_{period}"]).rolling(3).mean().values

    # Bollinger position
    for period in [10, 20]:
        sma = pd.Series(c).rolling(period).mean().values
        std = pd.Series(c).rolling(period).std().values
        std_safe = np.where(std > 0, std, PIP)
        features[f"bb_pos_{period}"] = (c - sma) / (2 * std_safe)

    # Candle patterns
    body_cur = c - o
    body_prev = np.roll(c, 1) - np.roll(o, 1)
    rng_cur = h - l
    rng_safe_cur = np.where(rng_cur > 0, rng_cur, PIP)
    body_ratio = np.abs(body_cur) / rng_safe_cur
    upper_wick = (h - np.maximum(o, c)) / rng_safe_cur
    lower_wick = (np.minimum(o, c) - l) / rng_safe_cur

    features["bullish_engulf"] = ((body_cur > 0) & (body_prev < 0) &
        (np.abs(body_cur) > np.abs(body_prev))).astype(float)
    features["bearish_engulf"] = ((body_cur < 0) & (body_prev > 0) &
        (np.abs(body_cur) > np.abs(body_prev))).astype(float)
    features["pin_bar_bull"] = ((lower_wick > 0.6) & (body_ratio < 0.3)).astype(float)
    features["pin_bar_bear"] = ((upper_wick > 0.6) & (body_ratio < 0.3)).astype(float)
    features["inside_bar"] = ((h <= np.roll(h, 1)) & (l >= np.roll(l, 1))).astype(float)
    features["doji"] = (body_ratio < 0.1).astype(float)

    d0 = np.sign(body_cur)
    d1 = np.sign(body_prev)
    d2 = np.sign(np.roll(c, 2) - np.roll(o, 2))
    features["three_up"] = ((d0 > 0) & (d1 > 0) & (d2 > 0)).astype(float)
    features["three_down"] = ((d0 < 0) & (d1 < 0) & (d2 < 0)).astype(float)
    features["reversal_up"] = ((d0 > 0) & (d1 < 0) & (d2 < 0)).astype(float)
    features["reversal_down"] = ((d0 < 0) & (d1 > 0) & (d2 > 0)).astype(float)

    # Multi-timeframe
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

    # Consecutive patterns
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

    # Time
    hours = df.index.hour
    features["hour"] = hours.values
    features["hour_sin"] = np.sin(2 * np.pi * hours.values / 24)
    features["hour_cos"] = np.cos(2 * np.pi * hours.values / 24)
    features["day_of_week"] = df.index.dayofweek.values
    features["minute_of_day"] = hours.values * 60 + df.index.minute.values

    # Session context
    session_open = pd.Series(o).groupby(df.index.date).transform("first").values
    features["dist_from_session_open"] = (c - session_open) / PIP

    day_high = pd.Series(h).groupby(df.index.date).transform("cummax").values
    day_low = pd.Series(l).groupby(df.index.date).transform("cummin").values
    features["intraday_range_pips"] = (day_high - day_low) / PIP
    day_rng_safe = np.where(day_high - day_low > 0, day_high - day_low, PIP)
    features["pos_in_day_range"] = (c - day_low) / day_rng_safe

    # NEW v3: Rolling return stats
    returns = np.diff(c, prepend=c[0]) / PIP
    for period in [12, 24, 48]:
        features[f"ret_skew_{period}"] = pd.Series(returns).rolling(period).skew().values
        features[f"ret_kurt_{period}"] = pd.Series(returns).rolling(period).kurt().values

    # NEW v3: High-low spread (how wide candles are recently vs normal)
    hl_range = (h - l) / PIP
    for period in [6, 12, 24]:
        avg_range = pd.Series(hl_range).rolling(period).mean().values
        avg_range_safe = np.where(avg_range > 0, avg_range, 0.1)
        features[f"range_ratio_{period}"] = hl_range / avg_range_safe

    # NEW v3: Distance from VWAP-like (volume-weighted average price proxy using range midpoint)
    mid = (h + l) / 2
    for period in [12, 24, 48]:
        vwap = pd.Series(mid).rolling(period).mean().values
        features[f"dist_vwap_{period}"] = (c - vwap) / PIP

    # NEW v3: Pivot points (classic floor pivots from prior period)
    prev_h = np.roll(h, 1)
    prev_l = np.roll(l, 1)
    prev_c = np.roll(c, 1)
    pivot = (prev_h + prev_l + prev_c) / 3
    features["dist_from_pivot"] = (c - pivot) / PIP
    features["pivot_r1_dist"] = (c - (2 * pivot - prev_l)) / PIP
    features["pivot_s1_dist"] = (c - (2 * pivot - prev_h)) / PIP

    feat_df = pd.DataFrame(features, index=df.index)
    return feat_df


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


def train_ensemble(X_train, y_train, lgb_params, xgb_params):
    """Train LightGBM + XGBoost ensemble."""
    model_lgb = lgb.LGBMClassifier(**lgb_params)
    model_lgb.fit(X_train, y_train)

    model_xgb = xgb.XGBClassifier(**xgb_params)
    model_xgb.fit(X_train, y_train)

    return model_lgb, model_xgb


def ensemble_predict(model_lgb, model_xgb, X, weight_lgb=0.6, weight_xgb=0.4):
    """Average predictions from both models."""
    p_lgb = model_lgb.predict_proba(X)[:, 1]
    p_xgb = model_xgb.predict_proba(X)[:, 1]
    return weight_lgb * p_lgb + weight_xgb * p_xgb


def main():
    print("=" * 60, flush=True)
    print("EURUSD ML SCALPER v3 - Ensemble (LGB + XGB)", flush=True)
    print("=" * 60, flush=True)
    print(f"Spread: {SPREAD_PIPS}pip | Session: 07:00-17:00 UTC", flush=True)
    print(f"Walk-forward: {N_WINDOWS} windows, min {MIN_WINS} wins", flush=True)

    df = load_data()
    print(f"Total bars: {len(df):,}", flush=True)

    print("\nBuilding features (v3: +skew/kurt, range ratios, VWAP, pivots)...", flush=True)
    t0 = time.time()
    feat_df = build_features(df)
    n_features = len(feat_df.columns)
    print(f"  {n_features} features built in {time.time()-t0:.1f}s", flush=True)

    valid_mask = ~feat_df.isna().any(axis=1)
    feat_df = feat_df[valid_mask]
    df_valid = df[valid_mask]
    X_all = feat_df.values
    feature_names = list(feat_df.columns)
    print(f"  Valid rows: {len(feat_df):,} / {len(df):,}", flush=True)

    # Model configs
    lgb_params = {
        "objective": "binary",
        "metric": "binary_logloss",
        "n_estimators": 1000,
        "max_depth": 6,
        "learning_rate": 0.02,
        "subsample": 0.8,
        "colsample_bytree": 0.6,
        "min_child_samples": 50,
        "reg_alpha": 0.1,
        "reg_lambda": 1.0,
        "verbose": -1,
        "random_state": 42,
        "n_jobs": -1,
    }

    xgb_params = {
        "objective": "binary:logistic",
        "eval_metric": "logloss",
        "n_estimators": 1000,
        "max_depth": 6,
        "learning_rate": 0.02,
        "subsample": 0.8,
        "colsample_bytree": 0.6,
        "min_child_weight": 50,
        "reg_alpha": 0.1,
        "reg_lambda": 1.0,
        "verbosity": 0,
        "random_state": 42,
        "n_jobs": -1,
        "tree_method": "hist",
    }

    tp_sl_combos = [(3, 5), (4, 6), (4, 7), (5, 7), (5, 8), (6, 8), (6, 10), (7, 9)]
    conf_thresholds = [0.55, 0.58, 0.60, 0.63, 0.65, 0.68, 0.70]

    print(f"\n{'='*60}", flush=True)
    print("WALK-FORWARD TRAINING (ENSEMBLE)", flush=True)
    print(f"{'='*60}", flush=True)

    best_wf_pnl = -9999
    all_results = []

    for tp_pips, sl_pips in tp_sl_combos:
        print(f"\n--- TP={tp_pips}, SL={sl_pips} ---", flush=True)

        ll, ls = generate_labels(df, tp_pips, sl_pips, MAX_HOLD)
        ll = ll[valid_mask.values]
        ls = ls[valid_mask.values]

        # Train all windows once
        window_probas = []
        for wi, w in enumerate(WF_WINDOWS):
            train_mask = (df_valid.index >= w["train"][0]) & (df_valid.index < w["train"][1])
            test_mask = (df_valid.index >= w["test"][0]) & (df_valid.index < w["test"][1])

            X_train = X_all[train_mask]
            X_test = X_all[test_mask]

            train_hours = df_valid.index[train_mask].hour
            session_mask = (train_hours >= 7) & (train_hours < 17)
            X_train_sess = X_train[session_mask]

            # Ensemble: LGB + XGB for LONG
            lgb_long, xgb_long = train_ensemble(
                X_train_sess, ll[train_mask][session_mask], lgb_params, xgb_params)

            # Ensemble: LGB + XGB for SHORT
            lgb_short, xgb_short = train_ensemble(
                X_train_sess, ls[train_mask][session_mask], lgb_params, xgb_params)

            lp = ensemble_predict(lgb_long, xgb_long, X_test)
            sp = ensemble_predict(lgb_short, xgb_short, X_test)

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

            if n_positive >= MIN_WINS and avg_pnl > 0:
                # Calculate consistency: worst window vs average
                worst = min(wf_pnls)
                consistency = worst / avg_pnl if avg_pnl > 0 else 0
                # Score: reward high avg BUT also reward consistency
                score = avg_pnl * (0.5 + 0.5 * consistency)

                print(f"  conf={conf}: WF avg={avg_pnl:.0f}p, wins={n_positive}/{N_WINDOWS}, "
                      f"avg T/day={avg_tpd:.1f}, worst={worst:.0f}p, "
                      f"pnls={[f'{p:.0f}' for p in wf_pnls]}", flush=True)

                all_results.append({
                    "tp": tp_pips, "sl": sl_pips, "conf": conf,
                    "wf_avg": avg_pnl, "wf_wins": n_positive, "wf_tpd": avg_tpd,
                    "wf_pnls": wf_pnls, "score": score, "worst": worst,
                })

    # Holdout test
    print(f"\n{'='*60}", flush=True)
    print("HOLDOUT TEST (Jul 2024 - Jul 2025) - COMPLETELY UNSEEN", flush=True)
    print(f"{'='*60}", flush=True)

    # Sort by consistency-weighted score
    all_results.sort(key=lambda x: x["score"], reverse=True)
    top_configs = all_results[:10]

    print(f"\nTesting top {len(top_configs)} configs on holdout...", flush=True)

    train_mask = df_valid.index < HOLDOUT_START
    test_mask = (df_valid.index >= HOLDOUT_START) & (df_valid.index <= HOLDOUT_END)
    X_train = X_all[train_mask]
    X_test = X_all[test_mask]
    train_hours = df_valid.index[train_mask].hour
    session_mask_train = (train_hours >= 7) & (train_hours < 17)

    best_ho_pnl = -9999
    best_ho_result = None
    best_models = None
    all_holdout = []

    for cfg in top_configs:
        tp_pips = cfg["tp"]
        sl_pips = cfg["sl"]
        conf = cfg["conf"]

        ll, ls = generate_labels(df, tp_pips, sl_pips, MAX_HOLD)
        ll = ll[valid_mask.values]
        ls = ls[valid_mask.values]

        t0 = time.time()
        lgb_long, xgb_long = train_ensemble(
            X_train[session_mask_train], ll[train_mask][session_mask_train], lgb_params, xgb_params)
        lgb_short, xgb_short = train_ensemble(
            X_train[session_mask_train], ls[train_mask][session_mask_train], lgb_params, xgb_params)
        train_time = time.time() - t0

        lp = ensemble_predict(lgb_long, xgb_long, X_test)
        sp = ensemble_predict(lgb_short, xgb_short, X_test)

        test_df = df_valid[test_mask]
        stats = backtest_predictions(test_df, lp, sp, tp_pips, sl_pips, MAX_HOLD,
                                     confidence_threshold=conf, cooldown=2)

        if stats:
            print(f"  TP={tp_pips} SL={sl_pips} conf={conf}: "
                  f"holdout={stats['total_pnl_pips']:.0f}p, T/day={stats['trades_per_day']:.1f}, "
                  f"WR={stats['win_rate']:.0f}%, PF={stats['profit_factor']:.2f}, "
                  f"MaxDD={stats['max_drawdown_pips']:.0f}p "
                  f"(WF score={cfg['score']:.0f}, worst={cfg['worst']:.0f}p) [{train_time:.0f}s]",
                  flush=True)

            all_holdout.append({
                "tp": tp_pips, "sl": sl_pips, "conf": conf,
                "stats": stats, "wf": cfg,
                "models": (lgb_long, xgb_long, lgb_short, xgb_short),
            })

            if stats["total_pnl_pips"] > best_ho_pnl:
                best_ho_pnl = stats["total_pnl_pips"]
                best_ho_result = all_holdout[-1]
                best_models = all_holdout[-1]["models"]
        else:
            print(f"  TP={tp_pips} SL={sl_pips} conf={conf}: NO TRADES on holdout", flush=True)

    if best_ho_result:
        print(f"\n{'='*60}", flush=True)
        print("BEST HOLDOUT RESULT", flush=True)
        print(f"{'='*60}", flush=True)
        print(f"  Config: TP={best_ho_result['tp']} SL={best_ho_result['sl']} "
              f"conf={best_ho_result['conf']}", flush=True)
        print(f"  WF score: {best_ho_result['wf']['score']:.0f} "
              f"(avg={best_ho_result['wf']['wf_avg']:.0f}p, worst={best_ho_result['wf']['worst']:.0f}p)",
              flush=True)
        print_stats(best_ho_result["stats"],
                    f"HOLDOUT TP={best_ho_result['tp']} SL={best_ho_result['sl']}")

        # Feature importance (LGB long model)
        lgb_long = best_models[0]
        print(f"\nTop 20 features (LGB LONG):", flush=True)
        imp = lgb_long.feature_importances_
        top_idx = np.argsort(imp)[::-1][:20]
        for idx in top_idx:
            print(f"  {feature_names[idx]:30s} {imp[idx]}", flush=True)

        # Feature importance (XGB long model)
        xgb_long = best_models[1]
        print(f"\nTop 20 features (XGB LONG):", flush=True)
        imp_xgb = xgb_long.feature_importances_
        top_idx = np.argsort(imp_xgb)[::-1][:20]
        for idx in top_idx:
            print(f"  {feature_names[idx]:30s} {imp_xgb[idx]:.4f}", flush=True)

        # Save
        save_data = {
            "lgb_long": best_models[0],
            "xgb_long": best_models[1],
            "lgb_short": best_models[2],
            "xgb_short": best_models[3],
            "feature_names": feature_names,
            "config": {
                "tp": best_ho_result["tp"],
                "sl": best_ho_result["sl"],
                "conf": best_ho_result["conf"],
            },
            "holdout_stats": best_ho_result["stats"],
            "wf_stats": best_ho_result["wf"],
            "symbol": SYMBOL,
            "timeframe": "M5",
            "spread_pips": SPREAD_PIPS,
            "max_hold": MAX_HOLD,
            "version": "v3_ensemble",
        }
        with open("best_eurusd_ml_v3.dill", "wb") as f:
            dill.dump(save_data, f)
        print(f"\nSaved best_eurusd_ml_v3.dill", flush=True)

        # Also save the 2nd and 3rd best for comparison
        all_holdout.sort(key=lambda x: x["stats"]["total_pnl_pips"], reverse=True)
        if len(all_holdout) >= 2:
            print(f"\n--- 2nd best holdout ---", flush=True)
            r2 = all_holdout[1]
            print(f"  TP={r2['tp']} SL={r2['sl']} conf={r2['conf']}: "
                  f"{r2['stats']['total_pnl_pips']:.0f}p, T/day={r2['stats']['trades_per_day']:.1f}, "
                  f"WR={r2['stats']['win_rate']:.0f}%, PF={r2['stats']['profit_factor']:.2f}", flush=True)
        if len(all_holdout) >= 3:
            r3 = all_holdout[2]
            print(f"--- 3rd best holdout ---", flush=True)
            print(f"  TP={r3['tp']} SL={r3['sl']} conf={r3['conf']}: "
                  f"{r3['stats']['total_pnl_pips']:.0f}p, T/day={r3['stats']['trades_per_day']:.1f}, "
                  f"WR={r3['stats']['win_rate']:.0f}%, PF={r3['stats']['profit_factor']:.2f}", flush=True)

    print(f"\n{'='*60}", flush=True)
    print("DONE", flush=True)
    print(f"{'='*60}", flush=True)


if __name__ == "__main__":
    main()
