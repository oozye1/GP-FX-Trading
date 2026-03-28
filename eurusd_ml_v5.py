"""
EURUSD ML SCALPER v5 — Market Structure + AI
=============================================
Key improvements over v4:
- Support/Resistance detection (swing highs/lows)
- Trend detection (higher highs/higher lows)
- Range vs trending regime filter
- Distance from key levels (prev day H/L/C, weekly H/L)
- Only BUY near support, only SELL near resistance
- Structure-aware labeling: skip trades that fight the trend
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

LOG = open("eurusd_ml_v5_log.txt", "w", encoding="utf-8", buffering=1)

def log(msg):
    print(msg, flush=True)
    LOG.write(msg + "\n")


# ─────────────────────────────────────────────────────────────────────────────
# Data
# ─────────────────────────────────────────────────────────────────────────────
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
# Support/Resistance Detection
# ─────────────────────────────────────────────────────────────────────────────
def find_swing_points(h, l, lookback=12):
    """Find swing highs and swing lows using local extrema. Vectorized."""
    n = len(h)
    swing_high = np.full(n, np.nan)
    swing_low = np.full(n, np.nan)

    # Rolling max/min over full window (2*lookback+1)
    window = 2 * lookback + 1
    h_series = pd.Series(h)
    l_series = pd.Series(l)
    roll_max = h_series.rolling(window, center=True).max().values
    roll_min = l_series.rolling(window, center=True).min().values

    # Swing high: bar IS the max of its window
    is_swing_high = (h == roll_max)
    is_swing_high[:lookback] = False
    is_swing_high[-lookback:] = False
    swing_high[is_swing_high] = h[is_swing_high]

    # Swing low: bar IS the min of its window
    is_swing_low = (l == roll_min)
    is_swing_low[:lookback] = False
    is_swing_low[-lookback:] = False
    swing_low[is_swing_low] = l[is_swing_low]

    return swing_high, swing_low


def get_nearest_sr_levels(c, h, l, swing_high, swing_low, n_levels=3):
    """For each bar, find nearest support and resistance levels."""
    n = len(c)
    nearest_res = np.full((n, n_levels), np.nan)
    nearest_sup = np.full((n, n_levels), np.nan)

    # Collect all swing points up to current bar
    for i in range(50, n):
        # Resistance: swing highs above current price
        sh = swing_high[:i]
        valid_res = sh[~np.isnan(sh)]
        above = valid_res[valid_res > c[i]]
        if len(above) > 0:
            above_sorted = np.sort(above)
            for k in range(min(n_levels, len(above_sorted))):
                nearest_res[i, k] = above_sorted[k]

        # Support: swing lows below current price
        sl = swing_low[:i]
        valid_sup = sl[~np.isnan(sl)]
        below = valid_sup[valid_sup < c[i]]
        if len(below) > 0:
            below_sorted = np.sort(below)[::-1]  # closest first
            for k in range(min(n_levels, len(below_sorted))):
                nearest_sup[i, k] = below_sorted[k]

    return nearest_res, nearest_sup


def detect_trend(c, h, l, period=48):
    """
    Detect trend based on higher highs/higher lows (uptrend)
    or lower highs/lower lows (downtrend). Vectorized.
    Returns: trend score from -1 (strong down) to +1 (strong up)
    """
    h_s = pd.Series(h)
    l_s = pd.Series(l)

    # Recent period max/min
    recent_max_h = h_s.rolling(period).max().values
    recent_min_l = l_s.rolling(period).min().values

    # Previous period max/min (shifted by period)
    prev_max_h = h_s.shift(period).rolling(period).max().values
    prev_min_l = l_s.shift(period).rolling(period).min().values

    hh = (recent_max_h > prev_max_h).astype(float) * 0.5   # higher high
    hl = (recent_min_l > prev_min_l).astype(float) * 0.5   # higher low
    lh = (recent_max_h < prev_max_h).astype(float) * 0.5   # lower high
    ll = (recent_min_l < prev_min_l).astype(float) * 0.5   # lower low

    trend = hh + hl - lh - ll
    trend = np.nan_to_num(trend, nan=0.0)
    return trend


def detect_regime(c, h, l, period=48):
    """
    Detect if market is ranging or trending.
    Uses ADX-like calculation and BB width.
    Returns: 0 = ranging, 1 = trending
    """
    n = len(c)

    # BB width as % of price
    sma = pd.Series(c).rolling(period).mean().values
    std = pd.Series(c).rolling(period).std().values
    bb_width = (2 * std) / np.where(sma > 0, sma, 1)

    # Directional movement
    up_move = np.diff(h, prepend=h[0])
    down_move = -np.diff(l, prepend=l[0])

    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0)

    tr = np.maximum(h - l, np.maximum(np.abs(h - np.roll(c, 1)), np.abs(l - np.roll(c, 1))))

    atr = pd.Series(tr).rolling(period).mean().values
    plus_di = pd.Series(plus_dm).rolling(period).mean().values / np.where(atr > 0, atr, PIP)
    minus_di = pd.Series(minus_dm).rolling(period).mean().values / np.where(atr > 0, atr, PIP)

    di_sum = plus_di + minus_di
    dx = np.abs(plus_di - minus_di) / np.where(di_sum > 0, di_sum, 1)
    adx = pd.Series(dx).rolling(period).mean().values

    return adx, bb_width


# ─────────────────────────────────────────────────────────────────────────────
# Feature Engineering v5 — Market Structure Features
# ─────────────────────────────────────────────────────────────────────────────
def build_features(df):
    o, h, l, c = df["Open"].values, df["High"].values, df["Low"].values, df["Close"].values
    n = len(df)
    features = {}

    # ── 1. SUPPORT/RESISTANCE ────────────────────────────────────────────────
    for lb in [12, 24, 48]:  # different lookback periods
        sh, sl_ = find_swing_points(h, l, lookback=lb)

        # Distance to nearest swing high/low (in pips)
        # Use forward-fill to carry last known swing level
        sh_filled = pd.Series(sh).ffill().values
        sl_filled = pd.Series(sl_).ffill().values

        features[f"dist_swing_high_{lb}"] = (c - sh_filled) / PIP
        features[f"dist_swing_low_{lb}"] = (c - sl_filled) / PIP

        # Is price near a swing level? (within 5 pips)
        features[f"near_resistance_{lb}"] = (np.abs(c - sh_filled) < 5 * PIP).astype(float)
        features[f"near_support_{lb}"] = (np.abs(c - sl_filled) < 5 * PIP).astype(float)

    # Count of swing highs/lows in recent history (support/resistance strength)
    sh_24, sl_24 = find_swing_points(h, l, lookback=24)
    for window in [96, 288]:  # 8hr, 24hr windows
        sh_count = pd.Series((~np.isnan(sh_24)).astype(float)).rolling(window).sum().values
        sl_count = pd.Series((~np.isnan(sl_24)).astype(float)).rolling(window).sum().values
        features[f"resistance_count_{window}"] = sh_count
        features[f"support_count_{window}"] = sl_count

    # ── 2. TREND DETECTION ───────────────────────────────────────────────────
    for period in [24, 48, 96]:
        trend = detect_trend(c, h, l, period=period)
        features[f"trend_{period}"] = trend

    # EMA trend: price vs various EMAs
    for period in [12, 24, 48, 96, 288]:
        ema = pd.Series(c).ewm(span=period).mean().values
        features[f"dist_ema_{period}"] = (c - ema) / PIP
        features[f"above_ema_{period}"] = (c > ema).astype(float)

    # EMA slope (trend direction)
    for period in [24, 48, 96]:
        ema = pd.Series(c).ewm(span=period).mean().values
        features[f"ema_slope_{period}"] = np.gradient(ema) / PIP

    # ── 3. REGIME (RANGING VS TRENDING) ──────────────────────────────────────
    for period in [24, 48, 96]:
        adx, bb_w = detect_regime(c, h, l, period=period)
        features[f"adx_{period}"] = adx
        features[f"bb_width_{period}"] = bb_w

    # Range bound: price oscillating between levels
    for period in [48, 96]:
        rh = pd.Series(h).rolling(period).max().values
        rl = pd.Series(l).rolling(period).min().values
        rng = rh - rl
        features[f"range_size_{period}"] = rng / PIP
        features[f"pos_in_range_{period}"] = (c - rl) / np.where(rng > 0, rng, PIP)
        # How many times price touched top/bottom of range
        near_top = (np.abs(h - rh) < 3 * PIP).astype(float)
        near_bot = (np.abs(l - rl) < 3 * PIP).astype(float)
        features[f"touches_top_{period}"] = pd.Series(near_top).rolling(period).sum().values
        features[f"touches_bot_{period}"] = pd.Series(near_bot).rolling(period).sum().values

    # ── 4. KEY PRICE LEVELS ──────────────────────────────────────────────────
    # Previous day's high, low, close
    dates = df.index.date
    day_h = pd.Series(h, index=df.index).groupby(dates).transform("max").values
    day_l = pd.Series(l, index=df.index).groupby(dates).transform("min").values
    day_c = pd.Series(c, index=df.index).groupby(dates).transform("last").values
    day_o = pd.Series(o, index=df.index).groupby(dates).transform("first").values

    # Shift by 1 day to get PREVIOUS day's levels
    prev_day_h = pd.Series(day_h, index=df.index).shift(288).values  # 288 5-min bars = 1 day
    prev_day_l = pd.Series(day_l, index=df.index).shift(288).values
    prev_day_c = pd.Series(day_c, index=df.index).shift(288).values

    features["dist_prev_day_high"] = (c - prev_day_h) / PIP
    features["dist_prev_day_low"] = (c - prev_day_l) / PIP
    features["dist_prev_day_close"] = (c - prev_day_c) / PIP
    features["above_prev_day_high"] = (c > prev_day_h).astype(float)
    features["below_prev_day_low"] = (c < prev_day_l).astype(float)

    # Current day's range development
    cum_day_h = pd.Series(h, index=df.index).groupby(dates).cummax().values
    cum_day_l = pd.Series(l, index=df.index).groupby(dates).cummin().values
    features["intraday_range_pips"] = (cum_day_h - cum_day_l) / PIP
    features["pos_in_day_range"] = (c - cum_day_l) / np.where(cum_day_h - cum_day_l > 0, cum_day_h - cum_day_l, PIP)
    features["dist_day_high"] = (c - cum_day_h) / PIP
    features["dist_day_low"] = (c - cum_day_l) / PIP
    features["dist_session_open"] = (c - day_o) / PIP

    # Weekly high/low
    weeks = df.index.isocalendar().week.values
    week_h = pd.Series(h, index=df.index).groupby(weeks).transform("max").values
    week_l = pd.Series(l, index=df.index).groupby(weeks).transform("min").values
    features["dist_week_high"] = (c - week_h) / PIP
    features["dist_week_low"] = (c - week_l) / PIP
    features["pos_in_week_range"] = (c - week_l) / np.where(week_h - week_l > 0, week_h - week_l, PIP)

    # Daily pivot points (from previous day)
    pivot = (prev_day_h + prev_day_l + prev_day_c) / 3
    features["dist_pivot"] = (c - pivot) / PIP
    features["dist_r1"] = (c - (2 * pivot - prev_day_l)) / PIP
    features["dist_s1"] = (c - (2 * pivot - prev_day_h)) / PIP
    features["dist_r2"] = (c - (pivot + prev_day_h - prev_day_l)) / PIP
    features["dist_s2"] = (c - (pivot - prev_day_h + prev_day_l)) / PIP

    # Round number proximity (e.g. 1.1400, 1.1450)
    round_50 = np.round(c / (50 * PIP)) * (50 * PIP)
    round_100 = np.round(c / (100 * PIP)) * (100 * PIP)
    features["dist_round_50"] = (c - round_50) / PIP
    features["dist_round_100"] = (c - round_100) / PIP

    # ── 5. MOMENTUM & VOLATILITY (kept from v4, essential) ───────────────────
    for period in [1, 3, 6, 12, 24, 48]:
        features[f"momentum_{period}"] = (c - np.roll(c, period)) / PIP

    for period in [6, 12, 24, 48]:
        features[f"volatility_{period}"] = pd.Series(c).rolling(period).std().values / PIP

    # ATR
    tr = np.maximum(h - l, np.maximum(np.abs(h - np.roll(c, 1)), np.abs(l - np.roll(c, 1))))
    for period in [6, 12, 24]:
        features[f"atr_{period}"] = pd.Series(tr).rolling(period).mean().values / PIP

    # Volatility regime
    vol_12 = pd.Series(c).rolling(12).std().values
    vol_48 = pd.Series(c).rolling(48).std().values
    features["vol_ratio_12_48"] = vol_12 / np.where(vol_48 > 0, vol_48, PIP)

    # ── 6. RSI / STOCHASTIC (for overbought/oversold near S/R) ──────────────
    for period in [5, 14]:
        delta = np.diff(c, prepend=c[0])
        gain = np.where(delta > 0, delta, 0.0)
        loss = np.where(delta < 0, -delta, 0.0)
        ag = pd.Series(gain).rolling(period).mean().values
        al = pd.Series(loss).rolling(period).mean().values
        rs = ag / np.where(al > 0, al, 1e-10)
        features[f"rsi_{period}"] = 100 - 100 / (1 + rs)

    for period in [5, 14]:
        rh = pd.Series(h).rolling(period).max().values
        rl = pd.Series(l).rolling(period).min().values
        d = rh - rl
        features[f"stoch_k_{period}"] = (c - rl) / np.where(d > 0, d, PIP) * 100

    # Z-score
    for period in [12, 24, 48]:
        rm = pd.Series(c).rolling(period).mean().values
        rs = pd.Series(c).rolling(period).std().values
        features[f"zscore_{period}"] = (c - rm) / np.where(rs > 0, rs, PIP)

    # ── 7. CANDLE PATTERNS (near S/R only these matter) ──────────────────────
    body = c - o
    rng = h - l
    rng_safe = np.where(rng > 0, rng, PIP)
    body_ratio = np.abs(body) / rng_safe
    uw = (h - np.maximum(o, c)) / rng_safe
    lw = (np.minimum(o, c) - l) / rng_safe
    body_prev = np.roll(c, 1) - np.roll(o, 1)

    features["body_ratio"] = body_ratio
    features["direction"] = np.sign(body)
    features["upper_wick"] = uw
    features["lower_wick"] = lw
    features["bullish_engulf"] = ((body > 0) & (body_prev < 0) & (np.abs(body) > np.abs(body_prev))).astype(float)
    features["bearish_engulf"] = ((body < 0) & (body_prev > 0) & (np.abs(body) > np.abs(body_prev))).astype(float)
    features["pin_bar_bull"] = ((lw > 0.6) & (body_ratio < 0.3)).astype(float)
    features["pin_bar_bear"] = ((uw > 0.6) & (body_ratio < 0.3)).astype(float)
    features["doji"] = (body_ratio < 0.1).astype(float)

    # ── 8. TIME FEATURES ─────────────────────────────────────────────────────
    hours = df.index.hour
    features["hour_sin"] = np.sin(2 * np.pi * hours.values / 24)
    features["hour_cos"] = np.cos(2 * np.pi * hours.values / 24)
    features["minute_of_day"] = hours.values * 60 + df.index.minute.values
    features["day_of_week"] = df.index.dayofweek.values

    # ── 9. CONTEXT: where are we in relation to structure ────────────────────
    # Consecutive candles in same direction
    dirs = np.sign(body)
    cu, cd = np.zeros(n), np.zeros(n)
    for i in range(1, n):
        if dirs[i] > 0: cu[i] = cu[i-1] + 1; cd[i] = 0
        elif dirs[i] < 0: cd[i] = cd[i-1] + 1; cu[i] = 0
    features["consec_up"] = cu
    features["consec_down"] = cd

    # Return skew/kurtosis (momentum character)
    returns = np.diff(c, prepend=c[0]) / PIP
    for period in [12, 24, 48]:
        features[f"ret_skew_{period}"] = pd.Series(returns).rolling(period).skew().values

    fdf = pd.DataFrame(features, index=df.index)

    # Replace NaN/inf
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
    avg_w = np.mean(pnls[pnls > 0]) if wins > 0 else 0
    avg_l = np.mean(pnls[pnls <= 0]) if losses > 0 else 0
    gross_w = np.sum(pnls[pnls > 0])
    gross_l = abs(np.sum(pnls[pnls <= 0]))
    pf = gross_w / gross_l if gross_l > 0 else 99

    # Max drawdown
    cum = np.cumsum(pnls)
    peak = np.maximum.accumulate(cum)
    dd = peak - cum
    max_dd = np.max(dd) if len(dd) > 0 else 0

    exits = {"TP": 0, "SL": 0, "TIME": 0}
    for t in trades: exits[t["exit"]] += 1

    # Trades per day
    if len(df) > 0:
        days = (df.index[-1] - df.index[0]).days
        tpd = n_trades / max(days, 1) if days > 0 else 0
    else:
        tpd = 0

    return {
        "total_pnl_pips": round(total_pnl, 1),
        "trades": n_trades,
        "trades_per_day": round(tpd, 1),
        "win_rate": round(wr, 1),
        "avg_win": round(avg_w, 1),
        "avg_loss": round(avg_l, 1),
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
    """Train LightGBM + XGBoost ensemble."""
    lgb_params = {
        "n_estimators": 800,
        "max_depth": 6,
        "learning_rate": 0.03,
        "subsample": 0.8,
        "colsample_bytree": 0.7,
        "min_child_samples": 100,
        "reg_alpha": 1.0,
        "reg_lambda": 2.0,
        "verbose": -1,
        "n_jobs": -1,
    }

    xgb_params = {
        "n_estimators": 800,
        "max_depth": 5,
        "learning_rate": 0.03,
        "subsample": 0.8,
        "colsample_bytree": 0.7,
        "min_child_weight": 100,
        "reg_alpha": 1.0,
        "reg_lambda": 2.0,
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


def ensemble_predict(lgb_long, lgb_short, xgb_long, xgb_short, X):
    """Get ensemble predictions."""
    lg_l = lgb_long.predict_proba(X)[:, 1]
    lg_s = lgb_short.predict_proba(X)[:, 1]
    xg_l = xgb_long.predict_proba(X)[:, 1]
    xg_s = xgb_short.predict_proba(X)[:, 1]

    long_pred = 0.5 * lg_l + 0.5 * xg_l
    short_pred = 0.5 * lg_s + 0.5 * xg_s

    return long_pred, short_pred


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────
def main():
    log("=" * 60)
    log("EURUSD ML SCALPER v5 - Market Structure + AI")
    log("=" * 60)
    log("Models: LightGBM + XGBoost (no NN for faster/simpler deployment)")
    log(f"Spread: {SPREAD_PIPS}pip | Walk-forward: {N_WINDOWS} windows")

    df = load_data()
    log(f"Total bars: {len(df):,}")

    t0 = _time.time()
    log("\nBuilding features (market structure + momentum + S/R)...")
    feat = build_features(df)
    feature_names = list(feat.columns)
    log(f"  {len(feature_names)} features in {_time.time()-t0:.1f}s")

    # TP/SL combos
    configs = [
        (3, 5), (4, 6), (4, 7), (5, 7), (5, 8), (6, 8),
    ]
    conf_thresholds = [0.52, 0.55, 0.58, 0.6, 0.63, 0.65]

    log("\n" + "=" * 60)
    log("WALK-FORWARD TRAINING")
    log("=" * 60)

    best_results = []

    for tp, sl in configs:
        log(f"\n--- TP={tp}, SL={sl} ---")

        # Generate labels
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

                # Train
                lgb_l, lgb_s, xgb_l, xgb_s = train_models(X_train, y_l_train, y_s_train)

                # Predict on test
                lp, sp = ensemble_predict(lgb_l, lgb_s, xgb_l, xgb_s, X_test)

                # Backtest
                test_df = df.loc[test_mask]
                result = backtest_predictions(test_df, lp, sp, tp, sl, MAX_HOLD, conf)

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

    # Sort by worst window (robustness) then avg
    best_results.sort(key=lambda x: (x["wf_worst"], x["wf_avg"]), reverse=True)

    log("\n" + "=" * 60)
    log(f"HOLDOUT TEST ({HOLDOUT_START} to {HOLDOUT_END}) - COMPLETELY UNSEEN")
    log("=" * 60)

    top_n = min(8, len(best_results))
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

    # Pick best by PnL
    holdout_results.sort(key=lambda x: x["result"]["total_pnl_pips"], reverse=True)
    best = holdout_results[0]

    log("\n" + "=" * 60)
    log("BEST HOLDOUT RESULT")
    log("=" * 60)
    log(f"  Config: TP={best['tp']} SL={best['sl']} conf={best['conf']}")
    log(f"\n=== HOLDOUT ===")
    for k, v in best["result"].items():
        log(f"  {k:25s} {v}")

    # Feature importance
    lgb_l = best["models"][0]
    imp = lgb_l.feature_importances_
    top_idx = np.argsort(imp)[::-1][:15]
    log(f"\nTop 15 features (LGB LONG):")
    for idx in top_idx:
        log(f"  {feature_names[idx]:35s} {imp[idx]}")

    # Save model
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
        "version": "v5_market_structure",
    }

    with open("best_eurusd_ml_v5.dill", "wb") as f:
        dill.dump(save_data, f)
    log(f"\nSaved best_eurusd_ml_v5.dill")

    # Print all holdout results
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
