"""
BB Scalper — Pure Rules, No ML
================================
The version that made +$144 on 7 trades this morning.
Restored to original logic. NO FILTERS. Just BB + 1min confirmation.

Now configured for XAUUSD (gold).

Usage:
    python bb_scalper.py --lot 1.0
    python bb_scalper.py --dry-run
"""

import sys
sys.stdout.reconfigure(line_buffering=True)
sys.stderr.reconfigure(line_buffering=True)

import argparse
import time
from datetime import datetime, timezone, timedelta

import numpy as np
import pandas as pd
import MetaTrader5 as mt5
import warnings
warnings.filterwarnings("ignore")


# ─────────────────────────────────────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────────────────────────────────────
SYMBOL = "XAUUSD"
POINT = 0.01       # Gold point size
POLL_SECONDS = 8
MAGIC_NUMBER = 272000
LOG_FILE = "bb_scalper_log.txt"

# Strategy params
BB_PERIOD = 20
BB_STD = 2.0
TP_DOLLARS = 2.0    # $2 TP per lot (200 points)
SL_DOLLARS = 1.5    # $1.50 SL per lot (150 points)
BAND_ZONE = 0.20    # Within 20% of band = "at the band"
MAX_SPREAD_DOLLARS = 1.0  # Max spread in dollars
COOLDOWN_MINUTES = 3


def log(msg):
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(line + "\n")


# ─────────────────────────────────────────────────────────────────────────────
# 1-min confirmation — original 5 checks from this morning
# ─────────────────────────────────────────────────────────────────────────────
def check_1min_buy(df_1m):
    if len(df_1m) < 4:
        return False, "not enough bars"

    close = df_1m['Close'].values
    high = df_1m['High'].values
    low = df_1m['Low'].values
    op = df_1m['Open'].values
    body = close - op
    rng = high - low

    lower_wick = np.minimum(close, op) - low

    # 1. Rejection wick
    if rng[-1] > 0 and lower_wick[-1] / rng[-1] > 0.5 and body[-1] >= 0:
        return True, "rejection wick"

    # 2. Bullish engulfing
    if body[-1] > 0 and body[-2] < 0 and abs(body[-1]) > abs(body[-2]):
        return True, "bullish engulfing"

    # 3. Momentum shift
    if len(body) >= 3 and body[-1] > 0 and body[-2] > 0 and body[-3] < 0:
        return True, "momentum shift"

    # 4. Higher lows
    if len(low) >= 3 and low[-1] > low[-2] and low[-2] > low[-3]:
        return True, "higher lows"

    # 5. Strong bullish bar
    if rng[-1] > 0 and body[-1] / rng[-1] > 0.6 and (close[-1] - low[-1]) / rng[-1] > 0.7:
        return True, "strong bull bar"

    return False, "no confirmation"


def check_1min_sell(df_1m):
    if len(df_1m) < 4:
        return False, "not enough bars"

    close = df_1m['Close'].values
    high = df_1m['High'].values
    low = df_1m['Low'].values
    op = df_1m['Open'].values
    body = close - op
    rng = high - low

    upper_wick = high - np.maximum(close, op)

    # 1. Rejection wick
    if rng[-1] > 0 and upper_wick[-1] / rng[-1] > 0.5 and body[-1] <= 0:
        return True, "rejection wick"

    # 2. Bearish engulfing
    if body[-1] < 0 and body[-2] > 0 and abs(body[-1]) > abs(body[-2]):
        return True, "bearish engulfing"

    # 3. Momentum shift
    if len(body) >= 3 and body[-1] < 0 and body[-2] < 0 and body[-3] > 0:
        return True, "momentum shift"

    # 4. Lower highs
    if len(high) >= 3 and high[-1] < high[-2] and high[-2] < high[-3]:
        return True, "lower highs"

    # 5. Strong bearish bar
    if rng[-1] > 0 and body[-1] / rng[-1] < -0.6 and (high[-1] - close[-1]) / rng[-1] > 0.7:
        return True, "strong bear bar"

    return False, "no confirmation"


# ─────────────────────────────────────────────────────────────────────────────
# Order management
# ─────────────────────────────────────────────────────────────────────────────
def place_order(symbol, direction, lot, tp_dollars, sl_dollars, magic, dry_run=False):
    tick = mt5.symbol_info_tick(symbol)
    if tick is None:
        return None

    if direction == "BUY":
        price = tick.ask
        sl = price - sl_dollars
        tp = price + tp_dollars
        order_type = mt5.ORDER_TYPE_BUY
    else:
        price = tick.bid
        sl = price + sl_dollars
        tp = price - tp_dollars
        order_type = mt5.ORDER_TYPE_SELL

    spread = tick.ask - tick.bid
    log(f"  ORDER: {direction} {lot} lot @ {price:.2f} SL={sl:.2f} TP={tp:.2f} (spread=${spread:.2f})")

    if dry_run:
        log(f"  (DRY RUN)")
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
        "comment": "BB scalp",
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
    positions = mt5.positions_get(symbol=symbol)
    if positions:
        for p in positions:
            if p.magic == magic:
                return True
    return False


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lot", type=float, default=0.1)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if not mt5.initialize():
        log("MT5 init failed")
        return

    info = mt5.account_info()
    log("=" * 60)
    log("BB SCALPER — Pure Rules, No ML — XAUUSD")
    log("=" * 60)
    log(f"Account: {info.login} | Balance: ${info.balance:.2f} | {'Demo' if info.trade_mode == 0 else 'LIVE'}")
    log(f"Symbol: {SYMBOL} | Lot: {args.lot} | Dry run: {args.dry_run}")
    log(f"Strategy: BB({BB_PERIOD}, {BB_STD}) mean reversion + 1min confirmation")
    log(f"TP=${TP_DOLLARS} | SL=${SL_DOLLARS} | Max spread=${MAX_SPREAD_DOLLARS}")
    log(f"Cooldown: {COOLDOWN_MINUTES}min | Polling every {POLL_SECONDS}s")
    log("")

    last_1min_bar = None
    cooldown_until = None

    try:
        while True:
            try:
                now = datetime.now(timezone.utc)

                # Skip if we have an open position
                if has_open_position(SYMBOL, MAGIC_NUMBER):
                    time.sleep(POLL_SECONDS)
                    continue

                # Cooldown
                if cooldown_until and now < cooldown_until:
                    time.sleep(POLL_SECONDS)
                    continue

                # ── Get 1-min bars for BB ──
                rates_1m = mt5.copy_rates_from_pos(SYMBOL, mt5.TIMEFRAME_M1, 0, 100)
                if rates_1m is None or len(rates_1m) < 50:
                    time.sleep(POLL_SECONDS)
                    continue

                df_1m = pd.DataFrame(rates_1m)
                df_1m['time'] = pd.to_datetime(df_1m['time'], unit='s', utc=True)
                df_1m = df_1m.set_index('time')
                df_1m = df_1m.rename(columns={'open': 'Open', 'high': 'High', 'low': 'Low', 'close': 'Close'})

                current_bar = df_1m.index[-1]

                # Only act on new 1-min bar
                if current_bar == last_1min_bar:
                    time.sleep(POLL_SECONDS)
                    continue
                last_1min_bar = current_bar

                # BB on 1-min
                close_1m = df_1m['Close'].values
                sma = pd.Series(close_1m).rolling(BB_PERIOD).mean().values
                std = pd.Series(close_1m).rolling(BB_PERIOD).std().values
                upper = sma + BB_STD * std
                lower = sma - BB_STD * std

                price = close_1m[-1]
                rng = upper[-1] - lower[-1]
                if rng <= 0 or np.isnan(rng):
                    time.sleep(POLL_SECONDS)
                    continue

                bb_pos = (price - lower[-1]) / rng

                # ── Determine zone ──
                zone = None
                if bb_pos <= BAND_ZONE:
                    zone = 'BUY'
                elif bb_pos >= (1.0 - BAND_ZONE):
                    zone = 'SELL'

                if zone is None:
                    time.sleep(POLL_SECONDS)
                    continue

                # ── 1-min confirmation ──
                if zone == 'BUY':
                    confirmed, reason = check_1min_buy(df_1m)
                else:
                    confirmed, reason = check_1min_sell(df_1m)

                # Check spread
                tick = mt5.symbol_info_tick(SYMBOL)
                spread = (tick.ask - tick.bid) if tick else 99

                if confirmed and spread <= MAX_SPREAD_DOLLARS:
                    log(f"SIGNAL: {zone} | BB pos={bb_pos:.2f} | 1min: {reason} | spread=${spread:.2f}")
                    result = place_order(SYMBOL, zone, args.lot, TP_DOLLARS, SL_DOLLARS, MAGIC_NUMBER, args.dry_run)
                    if result:
                        cooldown_until = now + timedelta(minutes=COOLDOWN_MINUTES)

                time.sleep(POLL_SECONDS)

            except KeyboardInterrupt:
                raise
            except Exception as e:
                log(f"ERROR: {e}")
                time.sleep(30)
                try:
                    mt5.initialize()
                except:
                    pass

    except KeyboardInterrupt:
        log("Stopped by user")
    finally:
        mt5.shutdown()
        log("Disconnected")


if __name__ == "__main__":
    main()
