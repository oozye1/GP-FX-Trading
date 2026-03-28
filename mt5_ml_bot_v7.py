"""
ML Scalper Bot v7 — Multi-Timeframe (5min setup + 1min entry)
==============================================================
5-min model identifies setup zones (BB context, trend, S/R)
1-min candles confirm entry timing (momentum shift, rejection wicks)

Usage:
    python mt5_ml_bot_v7.py                  # default: 0.1 lot
    python mt5_ml_bot_v7.py --lot 1.0        # 1 lot
    python mt5_ml_bot_v7.py --dry-run        # signal only, no orders
"""

import sys
sys.stdout.reconfigure(line_buffering=True)
sys.stderr.reconfigure(line_buffering=True)

import argparse
import time
from datetime import datetime, timezone, timedelta
from pathlib import Path

import dill
import numpy as np
import pandas as pd
import MetaTrader5 as mt5
import warnings
warnings.filterwarnings("ignore")


# ─────────────────────────────────────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────────────────────────────────────
SYMBOL = "EURUSD"
PIP = 0.0001
POLL_SECONDS = 10       # Check 1-min bars every 10 seconds
MAGIC_NUMBER = 314271
MODEL_FILE = "best_eurusd_ml_v6.dill"

LOG_FILE = "mt5_ml_bot_v7_log.txt"


def log(msg):
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(line + "\n")


# ─────────────────────────────────────────────────────────────────────────────
# Feature building (same as v6 training script)
# ─────────────────────────────────────────────────────────────────────────────
def build_features_5min(df):
    """Build v6 BB context features from 5-min OHLC DataFrame."""
    feat = pd.DataFrame(index=df.index)
    close = df['Close'].values
    high = df['High'].values
    low = df['Low'].values
    op = df['Open'].values

    for period in [20, 30]:
        sma = pd.Series(close).rolling(period).mean().values
        std = pd.Series(close).rolling(period).std().values
        upper = sma + 2 * std
        lower = sma - 2 * std
        width = (upper - lower) / PIP

        bb_pos = np.where(upper != lower, (close - lower) / (upper - lower), 0.5)
        feat[f'bb_pos_{period}'] = bb_pos
        feat[f'dist_upper_bb_{period}'] = (close - upper) / PIP
        feat[f'dist_lower_bb_{period}'] = (close - lower) / PIP
        feat[f'bb_width_{period}'] = width
        feat[f'bb_width_roc_{period}'] = pd.Series(width).pct_change(5).values * 100
        avg_width = pd.Series(width).rolling(50).mean().values
        feat[f'bb_width_vs_avg_{period}'] = np.where(avg_width > 0, width / avg_width, 1.0)
        feat[f'bb_squeeze_{period}'] = np.where(avg_width > 0, width / avg_width, 1.0)
        feat[f'bb_squeeze_{period}'] = np.where(feat[f'bb_squeeze_{period}'] < 0.5, 1, 0)

    # Move speed
    for n in [3, 6, 12]:
        feat[f'move_speed_{n}'] = (pd.Series(close).diff(n).values) / PIP / n

    # Move smoothness
    for n in [6, 12]:
        rets = pd.Series(close).diff().values
        net = pd.Series(close).diff(n).values
        abs_sum = pd.Series(np.abs(rets)).rolling(n).sum().values
        feat[f'move_smoothness_{n}'] = np.where(abs_sum > 0, net / abs_sum, 0)

    # Consecutive direction
    direction = np.sign(pd.Series(close).diff().values)
    consec = np.zeros(len(close))
    for i in range(1, len(close)):
        if direction[i] == direction[i-1] and direction[i] != 0:
            consec[i] = consec[i-1] + direction[i]
        else:
            consec[i] = direction[i]
    feat['consec_direction'] = consec

    # Band walk
    for period in [20]:
        sma = pd.Series(close).rolling(period).mean().values
        std = pd.Series(close).rolling(period).std().values
        upper = sma + 2 * std
        lower = sma - 2 * std
        near_upper = close > (upper - 0.3 * (upper - lower))
        near_lower = close < (lower + 0.3 * (upper - lower))
        for n in [4, 8]:
            feat[f'upper_walk_{n}'] = pd.Series(near_upper.astype(float)).rolling(n).mean().values
            feat[f'lower_walk_{n}'] = pd.Series(near_lower.astype(float)).rolling(n).mean().values

    # Candle features
    body = close - op
    rng = high - low
    feat['body_ratio'] = np.where(rng > 0, body / rng, 0)
    feat['direction'] = np.sign(body)

    # Conviction
    conviction = np.abs(body) / np.where(rng > 0, rng, 1)
    body_dir = body / np.where(rng > 0, rng, 1)
    for n in [3, 6]:
        feat[f'avg_conviction_{n}'] = pd.Series(conviction).rolling(n).mean().values
        feat[f'avg_body_dir_{n}'] = pd.Series(body_dir).rolling(n).mean().values

    # Rejection wicks
    upper_wick = high - np.maximum(close, op)
    lower_wick = np.minimum(close, op) - low
    feat['rejection_up'] = np.where(rng > 0, upper_wick / rng, 0)
    feat['rejection_down'] = np.where(rng > 0, lower_wick / rng, 0)

    # Bar size vs avg
    avg_rng = pd.Series(rng).rolling(20).mean().values
    feat['bar_size_vs_avg'] = np.where(avg_rng > 0, rng / avg_rng, 1)

    # EMA features
    ema20 = pd.Series(close).ewm(span=20).mean().values
    ema50 = pd.Series(close).ewm(span=50).mean().values
    feat['dist_ema20'] = (close - ema20) / PIP
    feat['dist_ema50'] = (close - ema50) / PIP
    feat['ema_trend'] = (ema20 - ema50) / PIP

    # RSI
    delta = pd.Series(close).diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / loss
    feat['rsi_14'] = (100 - 100 / (1 + rs)).values

    # Time features
    if hasattr(df.index, 'hour'):
        hours = df.index.hour + df.index.minute / 60
    else:
        hours = np.zeros(len(df))
    feat['hour_sin'] = np.sin(2 * np.pi * hours / 24)
    feat['hour_cos'] = np.cos(2 * np.pi * hours / 24)

    feat = feat.fillna(0)
    return feat


def check_1min_confirmation(df_1min, direction):
    """
    Check 1-min candles for entry confirmation.

    direction: 'BUY' or 'SELL'
    df_1min: last 10-15 1-min bars

    Returns: (confirmed: bool, reason: str)
    """
    if len(df_1min) < 5:
        return False, "not enough 1min bars"

    close = df_1min['Close'].values
    high = df_1min['High'].values
    low = df_1min['Low'].values
    op = df_1min['Open'].values

    body = close - op
    rng = high - low
    upper_wick = high - np.maximum(close, op)
    lower_wick = np.minimum(close, op) - low

    # Last 5 bars
    last5_close = close[-5:]
    last3_close = close[-3:]
    last_body = body[-1]
    last_rng = rng[-1]

    if direction == 'BUY':
        # Confirmation signals for BUY:

        # 1. Rejection wick — last bar has long lower wick (buyers stepping in)
        if last_rng > 0 and lower_wick[-1] / last_rng > 0.5 and last_body >= 0:
            return True, "rejection wick (long lower wick, bullish close)"

        # 2. Momentum shift — last 2 bars bullish after drop
        if len(body) >= 3 and body[-1] > 0 and body[-2] > 0 and body[-3] < 0:
            return True, "momentum shift (bearish to bullish)"

        # 3. Higher lows — last 3 bars making higher lows
        if len(low) >= 3 and low[-1] > low[-2] > low[-3]:
            return True, "higher lows forming"

        # 4. Bullish engulfing — current bar body bigger than previous and opposite direction
        if len(body) >= 2 and body[-1] > 0 and body[-2] < 0 and abs(body[-1]) > abs(body[-2]):
            return True, "bullish engulfing"

        # 5. Bounce — price was falling, last bar reversed up strongly
        if len(close) >= 4:
            was_falling = close[-4] > close[-3] > close[-2]
            bounced = close[-1] > close[-2] and (close[-1] - close[-2]) > 0.5 * (close[-3] - close[-2])
            if was_falling and bounced:
                return True, "bounce off low"

        return False, f"no BUY confirmation (body={last_body/PIP:.1f}p)"

    else:  # SELL
        # Confirmation signals for SELL:

        # 1. Rejection wick — last bar has long upper wick (sellers stepping in)
        if last_rng > 0 and upper_wick[-1] / last_rng > 0.5 and last_body <= 0:
            return True, "rejection wick (long upper wick, bearish close)"

        # 2. Momentum shift — last 2 bars bearish after rise
        if len(body) >= 3 and body[-1] < 0 and body[-2] < 0 and body[-3] > 0:
            return True, "momentum shift (bullish to bearish)"

        # 3. Lower highs — last 3 bars making lower highs
        if len(high) >= 3 and high[-1] < high[-2] < high[-3]:
            return True, "lower highs forming"

        # 4. Bearish engulfing
        if len(body) >= 2 and body[-1] < 0 and body[-2] > 0 and abs(body[-1]) > abs(body[-2]):
            return True, "bearish engulfing"

        # 5. Rejection — price was rising, last bar reversed down strongly
        if len(close) >= 4:
            was_rising = close[-4] < close[-3] < close[-2]
            rejected = close[-1] < close[-2] and (close[-2] - close[-1]) > 0.5 * (close[-2] - close[-3])
            if was_rising and rejected:
                return True, "rejection off high"

        return False, f"no SELL confirmation (body={last_body/PIP:.1f}p)"


# ─────────────────────────────────────────────────────────────────────────────
# Trading
# ─────────────────────────────────────────────────────────────────────────────
def place_order(symbol, direction, lot, tp_pips, sl_pips, magic, dry_run=False):
    """Place market order with SL/TP."""
    tick = mt5.symbol_info_tick(symbol)
    if tick is None:
        return None

    point = mt5.symbol_info(symbol).point

    if direction == "BUY":
        price = tick.ask
        sl = price - sl_pips * PIP
        tp = price + tp_pips * PIP
        order_type = mt5.ORDER_TYPE_BUY
    else:
        price = tick.bid
        sl = price + sl_pips * PIP
        tp = price - tp_pips * PIP
        order_type = mt5.ORDER_TYPE_SELL

    spread = (tick.ask - tick.bid) / PIP
    log(f"ORDER: {direction} {lot} lot {symbol} @ {price:.5f} SL={sl:.5f} TP={tp:.5f} (spread: {spread:.1f}p)")

    if dry_run:
        log("  (DRY RUN - no order placed)")
        return "dry_run"

    request = {
        "action": mt5.TRADE_ACTION_DEAL,
        "symbol": symbol,
        "volume": lot,
        "type": order_type,
        "price": price,
        "sl": sl,
        "tp": tp,
        "magic": magic,
        "comment": "MLv7 scalp",
        "type_time": mt5.ORDER_TIME_GTC,
        "type_filling": mt5.ORDER_FILLING_IOC,
    }
    result = mt5.order_send(request)
    if result is None or result.retcode != mt5.TRADE_RETCODE_DONE:
        log(f"  ORDER FAILED: {result}")
        return None
    log(f"  ORDER OK: ticket={result.order}")
    return result


def has_open_position(symbol, magic):
    """Check if we already have an open position."""
    positions = mt5.positions_get(symbol=symbol)
    if positions:
        for p in positions:
            if p.magic == magic:
                return True
    return False


# ─────────────────────────────────────────────────────────────────────────────
# Main loop
# ─────────────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lot", type=float, default=0.1)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--model", type=str, default=MODEL_FILE)
    args = parser.parse_args()

    # Connect to MT5
    if not mt5.initialize():
        log("MT5 init failed")
        return

    info = mt5.account_info()
    log(f"Connected to MT5")
    log(f"  Account: {info.login}")
    log(f"  Server:  {info.server}")
    log(f"  Balance: {info.balance:.2f} USD")
    log(f"  Mode: {'Demo' if info.trade_mode == 0 else 'Live'}")

    sym_info = mt5.symbol_info(SYMBOL)
    log(f"Symbol: {SYMBOL}")
    log(f"  Lot size: {args.lot}")
    log(f"  Dry run: {args.dry_run}")

    # Load model
    with open(args.model, "rb") as f:
        model = dill.load(f)

    version = model.get("version", "unknown")
    config = model["config"]
    tp = config["tp"]
    sl = config["sl"]
    conf_threshold = 0.15
    max_hold = model.get("max_hold", 24)
    feature_names = model["feature_names"]

    log(f"Model: {args.model} ({version})")
    log(f"  Config: TP={tp} SL={sl} conf={conf_threshold}")
    log(f"  Max hold: {max_hold} bars")
    log(f"")
    log(f"v7 MULTI-TIMEFRAME: 5min setup + 1min entry confirmation")
    log(f"  5min: BB context model identifies BUY/SELL zones")
    log(f"  1min: Confirms entry with momentum/wick/engulfing patterns")
    log(f"  Polling every {POLL_SECONDS}s for 1min confirmation")

    last_5min_bar = None
    current_zone = None       # 'BUY', 'SELL', or None
    zone_conf = 0.0
    zone_expire_time = None   # Zone expires after 5 min (next 5-min bar)

    try:
        while True:
            try:
                now = datetime.now(timezone.utc)

                # ── Get 5-min bars ──
                rates_5m = mt5.copy_rates_from_pos(SYMBOL, mt5.TIMEFRAME_M5, 0, 200)
                if rates_5m is None or len(rates_5m) < 100:
                    time.sleep(POLL_SECONDS)
                    continue

                df_5m = pd.DataFrame(rates_5m)
                df_5m['time'] = pd.to_datetime(df_5m['time'], unit='s', utc=True)
                df_5m = df_5m.set_index('time')
                df_5m = df_5m.rename(columns={'open': 'Open', 'high': 'High', 'low': 'Low', 'close': 'Close'})

                current_5min_bar = df_5m.index[-1]

                # ── New 5-min bar: re-evaluate zone ──
                if current_5min_bar != last_5min_bar:
                    last_5min_bar = current_5min_bar

                    # Build features and get model prediction
                    feat = build_features_5min(df_5m)
                    X = feat[feature_names].iloc[-1:].values

                    lgb_l = model['lgb_long'].predict_proba(X)[0][1]
                    xgb_l = model['xgb_long'].predict_proba(X)[0][1]
                    lgb_s = model['lgb_short'].predict_proba(X)[0][1]
                    xgb_s = model['xgb_short'].predict_proba(X)[0][1]

                    long_prob = 0.5 * lgb_l + 0.5 * xgb_l
                    short_prob = 0.5 * lgb_s + 0.5 * xgb_s

                    price = df_5m['Close'].iloc[-1]

                    old_zone = current_zone

                    if long_prob > conf_threshold and long_prob > short_prob:
                        current_zone = 'BUY'
                        zone_conf = long_prob
                        zone_expire_time = current_5min_bar + timedelta(minutes=5)
                        log(f"5MIN [{current_5min_bar}] ** BUY ZONE ** | conf={long_prob:.3f} vs {short_prob:.3f} | price={price:.5f}")
                    elif short_prob > conf_threshold and short_prob > long_prob:
                        current_zone = 'SELL'
                        zone_conf = short_prob
                        zone_expire_time = current_5min_bar + timedelta(minutes=5)
                        log(f"5MIN [{current_5min_bar}] ** SELL ZONE ** | conf={short_prob:.3f} vs {long_prob:.3f} | price={price:.5f}")
                    else:
                        current_zone = None
                        zone_conf = 0
                        log(f"5MIN [{current_5min_bar}] HOLD | long={long_prob:.3f} short={short_prob:.3f} (need>{conf_threshold}) | price={price:.5f}")

                # ── Check zone expiry ──
                if zone_expire_time and now > zone_expire_time:
                    if current_zone:
                        log(f"  Zone expired (waited full 5min bar, no 1min confirmation)")
                    current_zone = None
                    zone_conf = 0

                # ── If in a zone and no open position, check 1-min confirmation ──
                if current_zone and not has_open_position(SYMBOL, MAGIC_NUMBER):
                    rates_1m = mt5.copy_rates_from_pos(SYMBOL, mt5.TIMEFRAME_M1, 0, 15)
                    if rates_1m is not None and len(rates_1m) >= 5:
                        df_1m = pd.DataFrame(rates_1m)
                        df_1m['time'] = pd.to_datetime(df_1m['time'], unit='s', utc=True)
                        df_1m = df_1m.set_index('time')
                        df_1m = df_1m.rename(columns={'open': 'Open', 'high': 'High', 'low': 'Low', 'close': 'Close'})

                        confirmed, reason = check_1min_confirmation(df_1m, current_zone)

                        if not confirmed:
                            log(f"  1MIN check: {current_zone} zone active | {reason}")

                        if confirmed:
                            tick = mt5.symbol_info_tick(SYMBOL)
                            spread = (tick.ask - tick.bid) / PIP if tick else 99

                            log(f"1MIN CONFIRMED: {current_zone} | reason: {reason} | 5min_conf={zone_conf:.3f} | spread={spread:.1f}p")

                            if spread <= 2.0:  # Max 2 pip spread
                                result = place_order(SYMBOL, current_zone, args.lot, tp, sl, MAGIC_NUMBER, args.dry_run)
                                if result:
                                    current_zone = None  # Reset zone after entry
                                    zone_conf = 0
                            else:
                                log(f"  Spread too wide ({spread:.1f}p), skipping")

                time.sleep(POLL_SECONDS)

            except KeyboardInterrupt:
                raise
            except Exception as e:
                log(f"ERROR: {e}")
                time.sleep(30)
                try:
                    if not mt5.initialize():
                        log("MT5 reconnect failed")
                except:
                    pass

    except KeyboardInterrupt:
        log("Bot stopped by user")
    finally:
        mt5.shutdown()
        log("MT5 disconnected")


if __name__ == "__main__":
    main()
