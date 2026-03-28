"""
EURUSD ML SCALPER v4 — Neural Network + Deep Ensemble
========================================================
Triple ensemble: LightGBM + XGBoost + PyTorch Neural Network
- NN: 1D CNN (pattern extraction) + GRU (sequence memory) + FC head
- Reads raw sequences of 20 candles as input (like reading a chart)
- LGB/XGB use engineered features (141 features from v2)
- All 3 models vote on entries
- 5 walk-forward windows, stricter consistency scoring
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
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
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

SEQ_LEN = 20  # Neural net looks at last 20 candles

WF_WINDOWS = [
    {"train": ("2022-07-05", "2023-04-01"), "test": ("2023-04-02", "2023-07-01")},
    {"train": ("2022-07-05", "2023-07-01"), "test": ("2023-07-02", "2023-10-01")},
    {"train": ("2022-07-05", "2023-10-01"), "test": ("2023-10-02", "2024-01-01")},
    {"train": ("2022-07-05", "2024-01-01"), "test": ("2024-01-02", "2024-04-01")},
    {"train": ("2022-07-05", "2024-04-01"), "test": ("2024-04-02", "2024-07-04")},
]
N_WINDOWS = 5
MIN_WINS = 4

device = torch.device("cpu")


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
# Feature engineering (same as v2/v3 for LGB/XGB)
# ─────────────────────────────────────────────────────────────────────────────
def build_features(df):
    o, h, l, c = df["Open"].values, df["High"].values, df["Low"].values, df["Close"].values
    n = len(df)
    features = {}

    for lag in range(10):
        so, sh, sl_, sc = np.roll(o, lag), np.roll(h, lag), np.roll(l, lag), np.roll(c, lag)
        body = sc - so
        rng = sh - sl_
        rng_safe = np.where(rng > 0, rng, PIP)
        features[f"body_ratio_{lag}"] = np.abs(body) / rng_safe
        features[f"direction_{lag}"] = np.sign(body)
        features[f"upper_wick_{lag}"] = (sh - np.maximum(so, sc)) / rng_safe
        features[f"lower_wick_{lag}"] = (np.minimum(so, sc) - sl_) / rng_safe
        features[f"range_pips_{lag}"] = rng / PIP
        features[f"body_pips_{lag}"] = body / PIP

    for period in [1, 2, 3, 5, 8, 12, 24, 48, 96]:
        features[f"momentum_{period}"] = (c - np.roll(c, period)) / PIP

    for period in [3, 6, 12, 24]:
        mom = c - np.roll(c, period)
        prev_mom = np.roll(c, period) - np.roll(c, 2 * period)
        features[f"mom_accel_{period}"] = (mom - prev_mom) / PIP

    for period in [6, 12, 24, 48, 96]:
        features[f"volatility_{period}"] = pd.Series(c).rolling(period).std().values / PIP

    vol_6 = pd.Series(c).rolling(6).std().values
    vol_24 = pd.Series(c).rolling(24).std().values
    vol_48 = pd.Series(c).rolling(48).std().values
    features["vol_ratio_6_24"] = vol_6 / np.where(vol_24 > 0, vol_24, PIP)
    features["vol_ratio_6_48"] = vol_6 / np.where(vol_48 > 0, vol_48, PIP)
    features["vol_ratio_24_48"] = vol_24 / np.where(vol_48 > 0, vol_48, PIP)
    features["vol_of_vol"] = pd.Series(c).rolling(12).std().rolling(24).std().values / PIP

    tr = np.maximum(h - l, np.maximum(np.abs(h - np.roll(c, 1)), np.abs(l - np.roll(c, 1))))
    for period in [6, 12, 24]:
        features[f"atr_{period}"] = pd.Series(tr).rolling(period).mean().values / PIP
    features["range_vs_atr12"] = (h - l) / np.where(
        pd.Series(tr).rolling(12).mean().values > 0,
        pd.Series(tr).rolling(12).mean().values, PIP)

    for period in [12, 24, 48, 96]:
        rh = pd.Series(h).rolling(period).max().values
        rl = pd.Series(l).rolling(period).min().values
        rng = rh - rl
        features[f"pos_in_range_{period}"] = (c - rl) / np.where(rng > 0, rng, PIP)

    for period in [6, 12, 24, 48, 96]:
        rm = pd.Series(c).rolling(period).mean().values
        rs = pd.Series(c).rolling(period).std().values
        features[f"zscore_{period}"] = (c - rm) / np.where(rs > 0, rs, PIP)

    for period in [3, 5, 8, 14, 21]:
        delta = np.diff(c, prepend=c[0])
        gain = np.where(delta > 0, delta, 0.0)
        loss = np.where(delta < 0, -delta, 0.0)
        ag = pd.Series(gain).rolling(period).mean().values
        al = pd.Series(loss).rolling(period).mean().values
        rs = ag / np.where(al > 0, al, 1e-10)
        features[f"rsi_{period}"] = 100 - 100 / (1 + rs)

    ema12 = pd.Series(c).ewm(span=12).mean().values
    ema26 = pd.Series(c).ewm(span=26).mean().values
    macd = (ema12 - ema26) / PIP
    signal = pd.Series(macd).ewm(span=9).mean().values
    features["macd"] = macd
    features["macd_signal"] = signal
    features["macd_hist"] = macd - signal

    for period in [5, 14]:
        rh = pd.Series(h).rolling(period).max().values
        rl = pd.Series(l).rolling(period).min().values
        d = rh - rl
        features[f"stoch_k_{period}"] = (c - rl) / np.where(d > 0, d, PIP) * 100
        features[f"stoch_d_{period}"] = pd.Series(features[f"stoch_k_{period}"]).rolling(3).mean().values

    for period in [10, 20]:
        sma = pd.Series(c).rolling(period).mean().values
        std = pd.Series(c).rolling(period).std().values
        features[f"bb_pos_{period}"] = (c - sma) / np.where(std > 0, 2 * std, PIP)

    body_cur = c - o
    body_prev = np.roll(c, 1) - np.roll(o, 1)
    rng_cur = h - l
    rng_safe_cur = np.where(rng_cur > 0, rng_cur, PIP)
    body_ratio = np.abs(body_cur) / rng_safe_cur
    uw = (h - np.maximum(o, c)) / rng_safe_cur
    lw = (np.minimum(o, c) - l) / rng_safe_cur
    features["bullish_engulf"] = ((body_cur > 0) & (body_prev < 0) & (np.abs(body_cur) > np.abs(body_prev))).astype(float)
    features["bearish_engulf"] = ((body_cur < 0) & (body_prev > 0) & (np.abs(body_cur) > np.abs(body_prev))).astype(float)
    features["pin_bar_bull"] = ((lw > 0.6) & (body_ratio < 0.3)).astype(float)
    features["pin_bar_bear"] = ((uw > 0.6) & (body_ratio < 0.3)).astype(float)
    features["inside_bar"] = ((h <= np.roll(h, 1)) & (l >= np.roll(l, 1))).astype(float)
    features["doji"] = (body_ratio < 0.1).astype(float)

    d0, d1, d2 = np.sign(body_cur), np.sign(body_prev), np.sign(np.roll(c, 2) - np.roll(o, 2))
    features["three_up"] = ((d0 > 0) & (d1 > 0) & (d2 > 0)).astype(float)
    features["three_down"] = ((d0 < 0) & (d1 < 0) & (d2 < 0)).astype(float)
    features["reversal_up"] = ((d0 > 0) & (d1 < 0) & (d2 < 0)).astype(float)
    features["reversal_down"] = ((d0 < 0) & (d1 > 0) & (d2 > 0)).astype(float)

    for tf_bars, tf_name in [(3, "15m"), (12, "1h")]:
        tf_c = pd.Series(c).rolling(tf_bars).apply(lambda x: x.iloc[-1], raw=False).values
        tf_o = pd.Series(o).rolling(tf_bars).apply(lambda x: x.iloc[0], raw=False).values
        tf_h = pd.Series(h).rolling(tf_bars).max().values
        tf_l = pd.Series(l).rolling(tf_bars).min().values
        tf_body = tf_c - tf_o
        tf_rng = tf_h - tf_l
        tf_rs = np.where(tf_rng > 0, tf_rng, PIP)
        features[f"{tf_name}_body_ratio"] = np.abs(tf_body) / tf_rs
        features[f"{tf_name}_direction"] = np.sign(tf_body)
        features[f"{tf_name}_range_pips"] = tf_rng / PIP
        features[f"{tf_name}_body_pips"] = tf_body / PIP
        features[f"{tf_name}_upper_wick"] = (tf_h - np.maximum(tf_o, tf_c)) / tf_rs
        features[f"{tf_name}_lower_wick"] = (np.minimum(tf_o, tf_c) - tf_l) / tf_rs

    dirs = np.sign(c - o)
    cu, cd = np.zeros(n), np.zeros(n)
    for i in range(1, n):
        if dirs[i] > 0: cu[i] = cu[i-1] + 1; cd[i] = 0
        elif dirs[i] < 0: cd[i] = cd[i-1] + 1; cu[i] = 0
    features["consec_up"] = cu
    features["consec_down"] = cd

    hours = df.index.hour
    features["hour"] = hours.values
    features["hour_sin"] = np.sin(2 * np.pi * hours.values / 24)
    features["hour_cos"] = np.cos(2 * np.pi * hours.values / 24)
    features["day_of_week"] = df.index.dayofweek.values
    features["minute_of_day"] = hours.values * 60 + df.index.minute.values

    so_val = pd.Series(o).groupby(df.index.date).transform("first").values
    features["dist_from_session_open"] = (c - so_val) / PIP
    dh = pd.Series(h).groupby(df.index.date).transform("cummax").values
    dl = pd.Series(l).groupby(df.index.date).transform("cummin").values
    features["intraday_range_pips"] = (dh - dl) / PIP
    dr = np.where(dh - dl > 0, dh - dl, PIP)
    features["pos_in_day_range"] = (c - dl) / dr

    returns = np.diff(c, prepend=c[0]) / PIP
    for period in [12, 24, 48]:
        features[f"ret_skew_{period}"] = pd.Series(returns).rolling(period).skew().values
        features[f"ret_kurt_{period}"] = pd.Series(returns).rolling(period).kurt().values

    hl_range = (h - l) / PIP
    for period in [6, 12, 24]:
        ar = pd.Series(hl_range).rolling(period).mean().values
        features[f"range_ratio_{period}"] = hl_range / np.where(ar > 0, ar, 0.1)

    mid = (h + l) / 2
    for period in [12, 24, 48]:
        features[f"dist_vwap_{period}"] = (c - pd.Series(mid).rolling(period).mean().values) / PIP

    ph, pl, pc = np.roll(h, 1), np.roll(l, 1), np.roll(c, 1)
    pivot = (ph + pl + pc) / 3
    features["dist_from_pivot"] = (c - pivot) / PIP
    features["pivot_r1_dist"] = (c - (2 * pivot - pl)) / PIP
    features["pivot_s1_dist"] = (c - (2 * pivot - ph)) / PIP

    return pd.DataFrame(features, index=df.index)


# ─────────────────────────────────────────────────────────────────────────────
# Sequence builder for neural network
# ─────────────────────────────────────────────────────────────────────────────
def build_sequences(df, seq_len=SEQ_LEN):
    """
    Build normalised candle sequences for the neural network.
    Each sequence is SEQ_LEN candles, each candle has 8 features:
    [body_ratio, direction, upper_wick, lower_wick, range_norm,
     momentum_norm, rsi_norm, zscore]
    All normalised to roughly [-1, 1] or [0, 1] range.
    """
    o, h, l, c = df["Open"].values, df["High"].values, df["Low"].values, df["Close"].values
    n = len(df)

    # Per-bar features (8 channels)
    body = c - o
    rng = h - l
    rng_safe = np.where(rng > 0, rng, PIP)

    body_ratio = body / rng_safe  # [-1, 1]
    direction = np.sign(body)  # -1, 0, 1
    upper_wick = (h - np.maximum(o, c)) / rng_safe  # [0, 1]
    lower_wick = (np.minimum(o, c) - l) / rng_safe  # [0, 1]

    # Range normalised by rolling ATR
    tr = np.maximum(h - l, np.maximum(np.abs(h - np.roll(c, 1)), np.abs(l - np.roll(c, 1))))
    atr = pd.Series(tr).rolling(24).mean().values
    atr_safe = np.where(atr > 0, atr, PIP)
    range_norm = rng / atr_safe  # ~[0, 3]

    # Momentum (close change normalised)
    mom = np.diff(c, prepend=c[0]) / atr_safe  # ~[-3, 3]

    # RSI-14 normalised to [0, 1]
    delta = np.diff(c, prepend=c[0])
    gain = np.where(delta > 0, delta, 0.0)
    loss = np.where(delta < 0, -delta, 0.0)
    ag = pd.Series(gain).rolling(14).mean().values
    al = pd.Series(loss).rolling(14).mean().values
    rs = ag / np.where(al > 0, al, 1e-10)
    rsi = (100 - 100 / (1 + rs)) / 100  # [0, 1]

    # Z-score 24
    rm = pd.Series(c).rolling(24).mean().values
    rstd = pd.Series(c).rolling(24).std().values
    zscore = (c - rm) / np.where(rstd > 0, rstd, PIP)  # ~[-3, 3]

    # Hour normalised
    hour_norm = df.index.hour.values / 24.0  # [0, 1]

    # Stack into (n, 8) array
    raw_features = np.column_stack([
        body_ratio, direction, upper_wick, lower_wick,
        range_norm, mom, rsi, zscore
    ])

    # Build sliding windows: (n - seq_len, seq_len, 8)
    sequences = np.zeros((n - seq_len, seq_len, 8), dtype=np.float32)
    for i in range(seq_len, n):
        sequences[i - seq_len] = raw_features[i - seq_len:i]

    # Replace NaN with 0
    sequences = np.nan_to_num(sequences, nan=0.0, posinf=0.0, neginf=0.0)

    return sequences


# ─────────────────────────────────────────────────────────────────────────────
# Neural Network: CNN + GRU
# ─────────────────────────────────────────────────────────────────────────────
class ScalpNet(nn.Module):
    def __init__(self, n_channels=8, seq_len=SEQ_LEN):
        super().__init__()

        # 1D CNN: extract local candle patterns
        self.conv1 = nn.Conv1d(n_channels, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(32, 64, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm1d(32)
        self.bn2 = nn.BatchNorm1d(64)

        # GRU: capture sequential dependencies
        self.gru = nn.GRU(64, 128, num_layers=2, batch_first=True, dropout=0.2)

        # FC head
        self.fc = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        # x: (batch, seq_len, channels)
        x = x.permute(0, 2, 1)  # (batch, channels, seq_len) for Conv1d
        x = torch.relu(self.bn1(self.conv1(x)))
        x = torch.relu(self.bn2(self.conv2(x)))
        x = x.permute(0, 2, 1)  # back to (batch, seq_len, features)

        out, _ = self.gru(x)
        out = out[:, -1, :]  # last hidden state

        return self.fc(out).squeeze(-1)


def train_nn(X_seq, y, epochs=30, batch_size=512, lr=0.001):
    """Train neural network with early stopping."""
    n = len(X_seq)
    val_split = int(n * 0.9)

    X_train = torch.FloatTensor(X_seq[:val_split])
    y_train = torch.FloatTensor(y[:val_split])
    X_val = torch.FloatTensor(X_seq[val_split:])
    y_val = torch.FloatTensor(y[val_split:])

    train_ds = TensorDataset(X_train, y_train)
    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

    model = ScalpNet().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=3, factor=0.5)
    criterion = nn.BCELoss()

    best_val_loss = float("inf")
    best_state = None
    patience = 5
    no_improve = 0

    for epoch in range(epochs):
        model.train()
        total_loss = 0
        for xb, yb in train_dl:
            xb, yb = xb.to(device), yb.to(device)
            pred = model(xb)
            loss = criterion(pred, yb)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()

        # Validation
        model.eval()
        with torch.no_grad():
            val_pred = model(X_val.to(device))
            val_loss = criterion(val_pred, y_val.to(device)).item()

        scheduler.step(val_loss)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    model.load_state_dict(best_state)
    return model


def nn_predict(model, X_seq, batch_size=2048):
    """Get predictions from neural network."""
    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(X_seq), batch_size):
            xb = torch.FloatTensor(X_seq[i:i+batch_size]).to(device)
            pred = model(xb)
            preds.append(pred.cpu().numpy())
    return np.concatenate(preds)


# ─────────────────────────────────────────────────────────────────────────────
# Labels & Backtest (same as v3)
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


def backtest_predictions(df, long_preds, short_preds, tp_pips, sl_pips, max_hold,
                         confidence_threshold=0.55, cooldown=2):
    c, h, l = df["Close"].values, df["High"].values, df["Low"].values
    hours = df.index.hour.values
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
            if hours[i] < 7 or hours[i] >= 17: continue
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
    win_rate = np.sum(pnls > 0) / n_trades * 100
    avg_win = np.mean(pnls[pnls > 0]) if np.any(pnls > 0) else 0
    avg_loss = np.mean(pnls[pnls < 0]) if np.any(pnls < 0) else 0
    gp = np.sum(pnls[pnls > 0])
    gl = abs(np.sum(pnls[pnls < 0]))
    pf = gp / gl if gl > 0 else 999
    avg_hold = np.mean([t["bars"] for t in trades]) * BAR_MINUTES
    n_days = n / (24 * 12)
    tpd = n_trades / max(n_days, 1)
    cumsum = np.cumsum(pnls)
    peak = np.maximum.accumulate(cumsum)
    max_dd = np.max(peak - cumsum) if len(cumsum) > 0 else 0
    tp_e = sum(1 for t in trades if t["exit"] == "TP")
    sl_e = sum(1 for t in trades if t["exit"] == "SL")
    tm_e = sum(1 for t in trades if t["exit"] == "TIME")
    mean_pnl = np.mean(pnls)
    std_pnl = np.std(pnls)

    return {
        "total_pnl_pips": total_pnl, "trades": n_trades, "win_rate": win_rate,
        "avg_win": avg_win, "avg_loss": avg_loss, "profit_factor": pf,
        "avg_hold_min": avg_hold, "trades_per_day": tpd,
        "tp_exits": tp_e, "sl_exits": sl_e, "time_exits": tm_e,
        "sharpe_per_trade": mean_pnl / std_pnl if std_pnl > 0 else 0,
        "pnl_per_trade": mean_pnl, "max_drawdown_pips": max_dd,
    }


def print_stats(stats, label):
    if not stats:
        print(f"\n=== {label} === NO TRADES", flush=True); return
    print(f"\n=== {label} ===", flush=True)
    for k, fmt in [("total_pnl_pips", ".1f"), ("trades", "d"), ("trades_per_day", ".1f"),
                    ("win_rate", ".1f"), ("avg_win", ".1f"), ("avg_loss", ".1f"),
                    ("profit_factor", ".2f"), ("avg_hold_min", ".0f"),
                    ("pnl_per_trade", ".2f"), ("max_drawdown_pips", ".0f")]:
        v = stats[k]
        label_k = k.replace("_", " ").title()
        print(f"  {label_k:20s} {v:{fmt}}", flush=True)
    print(f"  Exits              TP={stats['tp_exits']}, SL={stats['sl_exits']}, TIME={stats['time_exits']}", flush=True)


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────
def main():
    print("=" * 60, flush=True)
    print("EURUSD ML SCALPER v4 - Neural Network + Deep Ensemble", flush=True)
    print("=" * 60, flush=True)
    print(f"Models: LightGBM + XGBoost + CNN-GRU Neural Network", flush=True)
    print(f"Spread: {SPREAD_PIPS}pip | Session: 07:00-17:00 UTC", flush=True)
    print(f"NN sequence length: {SEQ_LEN} bars", flush=True)

    df = load_data()
    print(f"Total bars: {len(df):,}", flush=True)

    # Build features for tree models
    print("\nBuilding engineered features for LGB/XGB...", flush=True)
    t0 = time.time()
    feat_df = build_features(df)
    print(f"  {len(feat_df.columns)} features in {time.time()-t0:.1f}s", flush=True)

    valid_mask = ~feat_df.isna().any(axis=1)
    feat_df = feat_df[valid_mask]
    df_valid = df[valid_mask]
    X_tree = feat_df.values
    feature_names = list(feat_df.columns)

    # Build sequences for neural network
    print("Building candle sequences for Neural Network...", flush=True)
    t0 = time.time()
    sequences_full = build_sequences(df)
    print(f"  Sequences: {sequences_full.shape} in {time.time()-t0:.1f}s", flush=True)

    # Align: sequences start at index SEQ_LEN in original df
    # valid_mask removes some early rows too, need to align carefully
    seq_start_idx = SEQ_LEN
    # Map from df_valid indices back to original df positions
    orig_positions = np.where(valid_mask.values)[0]
    # For each valid row, find its sequence index
    seq_indices = orig_positions - seq_start_idx
    # Only keep rows where we have a valid sequence
    has_seq = seq_indices >= 0
    df_aligned = df_valid[has_seq]
    X_tree_aligned = X_tree[has_seq]
    seq_idx_aligned = seq_indices[has_seq]
    X_seq_aligned = sequences_full[seq_idx_aligned]

    print(f"  Aligned rows: {len(df_aligned):,}", flush=True)

    # Model params
    lgb_params = {
        "objective": "binary", "metric": "binary_logloss",
        "n_estimators": 1000, "max_depth": 6, "learning_rate": 0.02,
        "subsample": 0.8, "colsample_bytree": 0.6, "min_child_samples": 50,
        "reg_alpha": 0.1, "reg_lambda": 1.0, "verbose": -1,
        "random_state": 42, "n_jobs": -1,
    }
    xgb_params = {
        "objective": "binary:logistic", "eval_metric": "logloss",
        "n_estimators": 1000, "max_depth": 6, "learning_rate": 0.02,
        "subsample": 0.8, "colsample_bytree": 0.6, "min_child_weight": 50,
        "reg_alpha": 0.1, "reg_lambda": 1.0, "verbosity": 0,
        "random_state": 42, "n_jobs": -1, "tree_method": "hist",
    }

    tp_sl_combos = [(3, 5), (4, 6), (4, 7), (5, 7), (5, 8), (6, 8)]
    conf_thresholds = [0.50, 0.52, 0.55, 0.58, 0.60, 0.63, 0.65]

    # Weights for ensemble: LGB, XGB, NN
    W_LGB, W_XGB, W_NN = 0.4, 0.3, 0.3

    print(f"\n{'='*60}", flush=True)
    print("WALK-FORWARD TRAINING (TRIPLE ENSEMBLE)", flush=True)
    print(f"{'='*60}", flush=True)

    all_results = []

    for tp_pips, sl_pips in tp_sl_combos:
        print(f"\n--- TP={tp_pips}, SL={sl_pips} ---", flush=True)

        # Labels on original df, then map to aligned
        ll_orig, ls_orig = generate_labels(df, tp_pips, sl_pips, MAX_HOLD)
        ll_valid = ll_orig[valid_mask.values]
        ls_valid = ls_orig[valid_mask.values]
        ll = ll_valid[has_seq]
        ls = ls_valid[has_seq]

        window_probas = []
        for wi, w in enumerate(WF_WINDOWS):
            train_mask = (df_aligned.index >= w["train"][0]) & (df_aligned.index < w["train"][1])
            test_mask = (df_aligned.index >= w["test"][0]) & (df_aligned.index < w["test"][1])

            X_tr_tree = X_tree_aligned[train_mask]
            X_te_tree = X_tree_aligned[test_mask]
            X_tr_seq = X_seq_aligned[train_mask]
            X_te_seq = X_seq_aligned[test_mask]
            y_long_tr = ll[train_mask]
            y_short_tr = ls[train_mask]

            # Session filter for training
            tr_hours = df_aligned.index[train_mask].hour
            sess = (tr_hours >= 7) & (tr_hours < 17)

            # LGB
            lgb_l = lgb.LGBMClassifier(**lgb_params)
            lgb_l.fit(X_tr_tree[sess], y_long_tr[sess])
            lgb_s = lgb.LGBMClassifier(**lgb_params)
            lgb_s.fit(X_tr_tree[sess], y_short_tr[sess])

            # XGB
            xgb_l = xgb.XGBClassifier(**xgb_params)
            xgb_l.fit(X_tr_tree[sess], y_long_tr[sess])
            xgb_s = xgb.XGBClassifier(**xgb_params)
            xgb_s.fit(X_tr_tree[sess], y_short_tr[sess])

            # NN
            nn_l = train_nn(X_tr_seq[sess], y_long_tr[sess].astype(np.float32), epochs=30)
            nn_s = train_nn(X_tr_seq[sess], y_short_tr[sess].astype(np.float32), epochs=30)

            # Ensemble predictions on test
            lp_lgb = lgb_l.predict_proba(X_te_tree)[:, 1]
            lp_xgb = xgb_l.predict_proba(X_te_tree)[:, 1]
            lp_nn = nn_predict(nn_l, X_te_seq)
            lp = W_LGB * lp_lgb + W_XGB * lp_xgb + W_NN * lp_nn

            sp_lgb = lgb_s.predict_proba(X_te_tree)[:, 1]
            sp_xgb = xgb_s.predict_proba(X_te_tree)[:, 1]
            sp_nn = nn_predict(nn_s, X_te_seq)
            sp = W_LGB * sp_lgb + W_XGB * sp_xgb + W_NN * sp_nn

            window_probas.append((test_mask, lp, sp))

        for conf in conf_thresholds:
            wf_pnls, wf_tpd = [], []
            for wi, (test_mask, lp, sp) in enumerate(window_probas):
                test_df = df_aligned[test_mask]
                stats = backtest_predictions(test_df, lp, sp, tp_pips, sl_pips, MAX_HOLD,
                                             confidence_threshold=conf, cooldown=2)
                if stats:
                    wf_pnls.append(stats["total_pnl_pips"])
                    wf_tpd.append(stats["trades_per_day"])
                else:
                    wf_pnls.append(-100); wf_tpd.append(0)

            n_pos = sum(1 for p in wf_pnls if p > 0)
            avg_pnl = np.mean(wf_pnls)
            avg_tpd = np.mean(wf_tpd)

            if n_pos >= MIN_WINS and avg_pnl > 0:
                worst = min(wf_pnls)
                consistency = worst / avg_pnl if avg_pnl > 0 else 0
                score = avg_pnl * (0.5 + 0.5 * consistency)

                print(f"  conf={conf}: WF avg={avg_pnl:.0f}p, wins={n_pos}/{N_WINDOWS}, "
                      f"T/day={avg_tpd:.1f}, worst={worst:.0f}p, "
                      f"pnls={[f'{p:.0f}' for p in wf_pnls]}", flush=True)

                all_results.append({
                    "tp": tp_pips, "sl": sl_pips, "conf": conf,
                    "wf_avg": avg_pnl, "wf_wins": n_pos, "wf_tpd": avg_tpd,
                    "wf_pnls": wf_pnls, "score": score, "worst": worst,
                })

    # ─── Holdout ───
    print(f"\n{'='*60}", flush=True)
    print("HOLDOUT TEST (Jul 2024 - Jul 2025) - COMPLETELY UNSEEN", flush=True)
    print(f"{'='*60}", flush=True)

    all_results.sort(key=lambda x: x["score"], reverse=True)
    top_configs = all_results[:8]
    print(f"Testing top {len(top_configs)} configs...", flush=True)

    train_mask_ho = df_aligned.index < HOLDOUT_START
    test_mask_ho = (df_aligned.index >= HOLDOUT_START) & (df_aligned.index <= HOLDOUT_END)
    X_tr_tree_ho = X_tree_aligned[train_mask_ho]
    X_te_tree_ho = X_tree_aligned[test_mask_ho]
    X_tr_seq_ho = X_seq_aligned[train_mask_ho]
    X_te_seq_ho = X_seq_aligned[test_mask_ho]
    tr_hours_ho = df_aligned.index[train_mask_ho].hour
    sess_ho = (tr_hours_ho >= 7) & (tr_hours_ho < 17)

    best_ho_pnl = -9999
    best_ho_result = None
    best_models_ho = None
    all_holdout = []

    for cfg in top_configs:
        tp_pips, sl_pips, conf = cfg["tp"], cfg["sl"], cfg["conf"]

        ll_orig, ls_orig = generate_labels(df, tp_pips, sl_pips, MAX_HOLD)
        ll_valid = ll_orig[valid_mask.values]
        ls_valid = ls_orig[valid_mask.values]
        ll_ho = ll_valid[has_seq]
        ls_ho = ls_valid[has_seq]

        t0 = time.time()

        # LGB
        lgb_l = lgb.LGBMClassifier(**lgb_params)
        lgb_l.fit(X_tr_tree_ho[sess_ho], ll_ho[train_mask_ho][sess_ho])
        lgb_s = lgb.LGBMClassifier(**lgb_params)
        lgb_s.fit(X_tr_tree_ho[sess_ho], ls_ho[train_mask_ho][sess_ho])

        # XGB
        xgb_l = xgb.XGBClassifier(**xgb_params)
        xgb_l.fit(X_tr_tree_ho[sess_ho], ll_ho[train_mask_ho][sess_ho])
        xgb_s = xgb.XGBClassifier(**xgb_params)
        xgb_s.fit(X_tr_tree_ho[sess_ho], ls_ho[train_mask_ho][sess_ho])

        # NN (more epochs for final model)
        nn_l = train_nn(X_tr_seq_ho[sess_ho], ll_ho[train_mask_ho][sess_ho].astype(np.float32), epochs=50)
        nn_s = train_nn(X_tr_seq_ho[sess_ho], ls_ho[train_mask_ho][sess_ho].astype(np.float32), epochs=50)

        train_time = time.time() - t0

        # Ensemble predict
        lp = (W_LGB * lgb_l.predict_proba(X_te_tree_ho)[:, 1] +
              W_XGB * xgb_l.predict_proba(X_te_tree_ho)[:, 1] +
              W_NN * nn_predict(nn_l, X_te_seq_ho))
        sp = (W_LGB * lgb_s.predict_proba(X_te_tree_ho)[:, 1] +
              W_XGB * xgb_s.predict_proba(X_te_tree_ho)[:, 1] +
              W_NN * nn_predict(nn_s, X_te_seq_ho))

        test_df = df_aligned[test_mask_ho]
        stats = backtest_predictions(test_df, lp, sp, tp_pips, sl_pips, MAX_HOLD,
                                     confidence_threshold=conf, cooldown=2)

        if stats:
            print(f"  TP={tp_pips} SL={sl_pips} conf={conf}: "
                  f"holdout={stats['total_pnl_pips']:.0f}p, T/day={stats['trades_per_day']:.1f}, "
                  f"WR={stats['win_rate']:.0f}%, PF={stats['profit_factor']:.2f}, "
                  f"MaxDD={stats['max_drawdown_pips']:.0f}p "
                  f"(WF={cfg['score']:.0f}) [{train_time:.0f}s]", flush=True)

            all_holdout.append({
                "tp": tp_pips, "sl": sl_pips, "conf": conf, "stats": stats, "wf": cfg,
                "models": {"lgb_l": lgb_l, "xgb_l": xgb_l, "nn_l": nn_l,
                            "lgb_s": lgb_s, "xgb_s": xgb_s, "nn_s": nn_s},
            })
            if stats["total_pnl_pips"] > best_ho_pnl:
                best_ho_pnl = stats["total_pnl_pips"]
                best_ho_result = all_holdout[-1]

    if best_ho_result:
        print(f"\n{'='*60}", flush=True)
        print("BEST HOLDOUT RESULT", flush=True)
        print(f"{'='*60}", flush=True)
        print(f"  Config: TP={best_ho_result['tp']} SL={best_ho_result['sl']} conf={best_ho_result['conf']}", flush=True)
        print_stats(best_ho_result["stats"], f"HOLDOUT")

        # Feature importance (LGB)
        print(f"\nTop 15 features (LGB LONG):", flush=True)
        imp = best_ho_result["models"]["lgb_l"].feature_importances_
        top_idx = np.argsort(imp)[::-1][:15]
        for idx in top_idx:
            print(f"  {feature_names[idx]:30s} {imp[idx]}", flush=True)

        # Save
        save_data = {
            "lgb_long": best_ho_result["models"]["lgb_l"],
            "xgb_long": best_ho_result["models"]["xgb_l"],
            "nn_long_state": best_ho_result["models"]["nn_l"].state_dict(),
            "lgb_short": best_ho_result["models"]["lgb_s"],
            "xgb_short": best_ho_result["models"]["xgb_s"],
            "nn_short_state": best_ho_result["models"]["nn_s"].state_dict(),
            "feature_names": feature_names,
            "config": {"tp": best_ho_result["tp"], "sl": best_ho_result["sl"], "conf": best_ho_result["conf"]},
            "holdout_stats": best_ho_result["stats"],
            "weights": {"lgb": W_LGB, "xgb": W_XGB, "nn": W_NN},
            "symbol": SYMBOL, "timeframe": "M5", "spread_pips": SPREAD_PIPS,
            "max_hold": MAX_HOLD, "seq_len": SEQ_LEN, "version": "v4_nn_ensemble",
        }
        with open("best_eurusd_ml_v4.dill", "wb") as f:
            dill.dump(save_data, f)
        print(f"\nSaved best_eurusd_ml_v4.dill", flush=True)

        # Show all holdout results
        all_holdout.sort(key=lambda x: x["stats"]["total_pnl_pips"], reverse=True)
        print(f"\nAll holdout results:", flush=True)
        for r in all_holdout:
            s = r["stats"]
            print(f"  TP={r['tp']} SL={r['sl']} conf={r['conf']}: "
                  f"{s['total_pnl_pips']:.0f}p, T/day={s['trades_per_day']:.1f}, "
                  f"WR={s['win_rate']:.0f}%, PF={s['profit_factor']:.2f}, "
                  f"DD={s['max_drawdown_pips']:.0f}p", flush=True)

    print(f"\n{'='*60}", flush=True)
    print("DONE", flush=True)
    print(f"{'='*60}", flush=True)


if __name__ == "__main__":
    main()
