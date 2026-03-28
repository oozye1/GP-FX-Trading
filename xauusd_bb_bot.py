"""XAUUSD BB Offset Scalper — Live Bot
=====================================
Strategy: BB(20, 2) offset +10
  - Price drops below offset lower BB → BUY
  - Price rises above offset upper BB → SELL
  - Exit at middle BB (current) or $3 stop loss
  - Max hold 60 bars (60 min)

Usage:
    python xauusd_bb_bot.py                  # default: 0.1 lot, BUY+SELL
    python xauusd_bb_bot.py --lot 0.2        # 0.2 lot
    python xauusd_bb_bot.py --buy-only       # BUY side only
    python xauusd_bb_bot.py --dry-run        # signal only, no orders
"""
import sys
sys.stdout.reconfigure(line_buffering=True)
sys.stderr.reconfigure(line_buffering=True)

import argparse
import time
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import MetaTrader5 as mt5
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────────────────────────────────────
SYMBOL = "XAUUSD"
BB_LEN = 20
BB_STD = 2
OFFSET = 10
SL_DOLLARS = 4.0       # $4 stop loss (in price, not pips)
MIN_PENETRATION = 0.0  # Enter on any BB break
MAX_HOLD = 60           # 60 bars = 60 min
POLL_SECONDS = 5        # Check every 5 seconds
MAGIC_NUMBER = 314272
LOG_FILE = "xauusd_bb_bot_log.txt"
COOLDOWN_BARS = 3       # Wait 3 bars after a trade


def log(msg):
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(line + "\n")


# ─────────────────────────────────────────────────────────────────────────────
# BB calculation
# ─────────────────────────────────────────────────────────────────────────────
def calc_bb(close_arr):
    """Calculate BB(20,2) with offset +10. Returns (offset_upper, offset_lower, middle)."""
    n = len(close_arr)
    if n < BB_LEN + OFFSET:
        return None, None, None

    sma = pd.Series(close_arr).rolling(BB_LEN).mean().values
    std = pd.Series(close_arr).rolling(BB_LEN).std().values
    upper = sma + BB_STD * std
    lower = sma - BB_STD * std
    middle = sma

    # Offset +10: compare current price to BB from 10 bars ago
    offset_upper = np.full(n, np.nan)
    offset_lower = np.full(n, np.nan)
    offset_upper[OFFSET:] = upper[:-OFFSET]
    offset_lower[OFFSET:] = lower[:-OFFSET]

    # EMA 50 for trend filter
    ema50 = pd.Series(close_arr).ewm(span=50).mean().values

    return offset_upper, offset_lower, middle, ema50


# ─────────────────────────────────────────────────────────────────────────────
# Trading
# ─────────────────────────────────────────────────────────────────────────────
def place_order(symbol, direction, lot, sl_price, magic, dry_run=False):
    """Place market order with SL only (TP managed by middle BB)."""
    tick = mt5.symbol_info_tick(symbol)
    if tick is None:
        log("  ERROR: No tick data")
        return None

    if direction == "BUY":
        price = tick.ask
        order_type = mt5.ORDER_TYPE_BUY
    else:
        price = tick.bid
        order_type = mt5.ORDER_TYPE_SELL

    spread = (tick.ask - tick.bid)
    log(f"ORDER: {direction} {lot} lot {symbol} @ {price:.2f} SL={sl_price:.2f} (spread: ${spread:.2f})")

    if dry_run:
        log("  (DRY RUN - no order placed)")
        return "dry_run"

    request = {
        "action": mt5.TRADE_ACTION_DEAL,
        "symbol": symbol,
        "volume": lot,
        "type": order_type,
        "price": price,
        "sl": sl_price,
        "magic": magic,
        "comment": "BB offset scalp",
        "type_time": mt5.ORDER_TIME_GTC,
        "type_filling": mt5.ORDER_FILLING_IOC,
    }
    result = mt5.order_send(request)
    if result is None or result.retcode != mt5.TRADE_RETCODE_DONE:
        log(f"  ORDER FAILED: {result}")
        return None
    log(f"  ORDER OK: ticket={result.order}")
    return result


def close_position(position, dry_run=False):
    """Close an open position."""
    tick = mt5.symbol_info_tick(position.symbol)
    if tick is None:
        return None

    if position.type == mt5.ORDER_TYPE_BUY:
        price = tick.bid
        order_type = mt5.ORDER_TYPE_SELL
    else:
        price = tick.ask
        order_type = mt5.ORDER_TYPE_BUY

    if dry_run:
        log(f"  CLOSE (DRY RUN): ticket={position.ticket} @ {price:.2f}")
        return "dry_run"

    request = {
        "action": mt5.TRADE_ACTION_DEAL,
        "symbol": position.symbol,
        "volume": position.volume,
        "type": order_type,
        "position": position.ticket,
        "price": price,
        "magic": MAGIC_NUMBER,
        "comment": "BB offset close",
        "type_time": mt5.ORDER_TIME_GTC,
        "type_filling": mt5.ORDER_FILLING_IOC,
    }
    result = mt5.order_send(request)
    if result is None or result.retcode != mt5.TRADE_RETCODE_DONE:
        log(f"  CLOSE FAILED: {result}")
        return None
    log(f"  CLOSE OK: ticket={position.ticket}")
    return result


def get_my_position(symbol, magic):
    """Get our open position if any."""
    positions = mt5.positions_get(symbol=symbol)
    if positions:
        for p in positions:
            if p.magic == magic:
                return p
    return None


# ─────────────────────────────────────────────────────────────────────────────
# Main loop
# ─────────────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lot", type=float, default=0.1)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--buy-only", action="store_true")
    args = parser.parse_args()

    if not mt5.initialize():
        log("MT5 init failed")
        return

    info = mt5.account_info()
    log(f"Connected to MT5")
    log(f"  Account: {info.login}")
    log(f"  Server:  {info.server}")
    log(f"  Balance: {info.balance:.2f} USD")
    log(f"  Mode: {'Demo' if info.trade_mode == 0 else 'Live'}")
    log(f"Symbol: {SYMBOL}")
    log(f"  Lot size: {args.lot}")
    log(f"  Dry run: {args.dry_run}")
    log(f"  Buy only: {args.buy_only}")
    log(f"")
    log(f"BB OFFSET SCALPER")
    log(f"  BB({BB_LEN}, {BB_STD}) offset +{OFFSET}")
    log(f"  SL: ${SL_DOLLARS}")
    log(f"  Max hold: {MAX_HOLD} bars")
    log(f"  Cooldown: {COOLDOWN_BARS} bars")
    log(f"  Polling every {POLL_SECONDS}s")

    last_1min_bar = None
    entry_bar_idx = 0
    bar_count = 0
    cooldown = 0
    new_bar = False

    try:
        while True:
            try:
                # Get 1-min bars — use index -2 (last CLOSED bar) for signals
                rates = mt5.copy_rates_from_pos(SYMBOL, mt5.TIMEFRAME_M1, 0, 200)
                if rates is None or len(rates) < BB_LEN + OFFSET + 5:
                    time.sleep(POLL_SECONDS)
                    continue

                df = pd.DataFrame(rates)
                df['time'] = pd.to_datetime(df['time'], unit='s', utc=True)
                close = df['close'].values
                current_bar = df['time'].iloc[-1]

                # Only act on NEW bar (means previous bar just closed)
                new_bar = False
                if current_bar != last_1min_bar:
                    last_1min_bar = current_bar
                    bar_count += 1
                    new_bar = True
                    if cooldown > 0:
                        cooldown -= 1

                # Calculate BB on closed bars (exclude current forming bar)
                closed_close = close[:-1]
                result = calc_bb(closed_close)
                if result[0] is None:
                    time.sleep(POLL_SECONDS)
                    continue
                offset_upper, offset_lower, middle, ema50 = result

                # Use last CLOSED bar's values for signals
                price = closed_close[-1]
                off_upper = offset_upper[-1]
                off_lower = offset_lower[-1]
                mid = middle[-1]
                # Trend filter: EMA50 slope over last 10 bars
                ema_now = ema50[-1]
                ema_prev = ema50[-10] if len(ema50) >= 10 else ema50[0]
                ema_slope = ema_now - ema_prev  # positive = uptrend, negative = downtrend
                # But use live price for exit management
                live_price = close[-1]

                if np.isnan(off_upper) or np.isnan(off_lower) or np.isnan(mid):
                    time.sleep(POLL_SECONDS)
                    continue

                # Check existing position — use LIVE price for exits
                pos = get_my_position(SYMBOL, MAGIC_NUMBER)

                if pos is not None:
                    # Manage open position
                    bars_held = bar_count - entry_bar_idx
                    pnl = pos.profit
                    # Use current middle BB (from closed bars) for exit target
                    current_mid = mid

                    if pos.type == mt5.ORDER_TYPE_BUY:
                        if live_price >= current_mid:
                            log(f"EXIT BUY: price {live_price:.2f} >= middle BB {current_mid:.2f} | PnL=${pnl:.2f} | {bars_held} bars")
                            close_position(pos, args.dry_run)
                            cooldown = COOLDOWN_BARS
                        elif bars_held >= MAX_HOLD:
                            log(f"EXIT BUY: max hold {MAX_HOLD} bars | PnL=${pnl:.2f}")
                            close_position(pos, args.dry_run)
                            cooldown = COOLDOWN_BARS
                    else:
                        if live_price <= current_mid:
                            log(f"EXIT SELL: price {live_price:.2f} <= middle BB {current_mid:.2f} | PnL=${pnl:.2f} | {bars_held} bars")
                            close_position(pos, args.dry_run)
                            cooldown = COOLDOWN_BARS
                        elif bars_held >= MAX_HOLD:
                            log(f"EXIT SELL: max hold {MAX_HOLD} bars | PnL=${pnl:.2f}")
                            close_position(pos, args.dry_run)
                            cooldown = COOLDOWN_BARS

                else:
                    # No position — ONLY enter on new closed bar
                    if not new_bar or cooldown > 0:
                        # Log status every 5 new bars
                        if new_bar and bar_count % 5 == 0:
                            dist_lower = price - off_lower
                            dist_upper = off_upper - price
                            log(f"WAIT: close={price:.2f} | offBB=[{off_lower:.2f}, {off_upper:.2f}] | mid={mid:.2f} | ema_slope=${ema_slope:.2f} | to_lower=${dist_lower:.2f} to_upper=${dist_upper:.2f}")
                    else:
                        tick = mt5.symbol_info_tick(SYMBOL)
                        spread = (tick.ask - tick.bid) if tick else 99

                        penetration_below = off_lower - price
                        penetration_above = price - off_upper

                        if price < off_lower:
                            # BUY signal — last closed bar closed below offset lower BB
                            if ema_slope < -2.0:
                                log(f"SKIP BUY: closed {price:.2f} < lower BB {off_lower:.2f} but EMA50 falling (slope=${ema_slope:.2f})")
                            elif penetration_below < MIN_PENETRATION:
                                log(f"SKIP BUY: closed {price:.2f} < lower BB {off_lower:.2f} but penetration only ${penetration_below:.2f} (need ${MIN_PENETRATION})")
                            else:
                                sl_price = tick.ask - SL_DOLLARS
                                log(f"SIGNAL BUY: closed {price:.2f} < offset lower BB {off_lower:.2f} | penetration=${penetration_below:.2f} | mid={mid:.2f} | ema_slope=${ema_slope:.2f} | spread=${spread:.2f}")

                                if spread <= 0.80:
                                    result = place_order(SYMBOL, "BUY", args.lot, sl_price, MAGIC_NUMBER, args.dry_run)
                                    if result:
                                        entry_bar_idx = bar_count
                                        cooldown = COOLDOWN_BARS
                                else:
                                    log(f"  Spread too wide (${spread:.2f}), skipping")

                        elif not args.buy_only and price > off_upper:
                            # SELL signal — last closed bar closed above offset upper BB
                            if ema_slope > 2.0:
                                log(f"SKIP SELL: closed {price:.2f} > upper BB {off_upper:.2f} but EMA50 rising (slope=${ema_slope:.2f})")
                            elif penetration_above < MIN_PENETRATION:
                                log(f"SKIP SELL: closed {price:.2f} > upper BB {off_upper:.2f} but penetration only ${penetration_above:.2f} (need ${MIN_PENETRATION})")
                            else:
                                sl_price = tick.bid + SL_DOLLARS
                                log(f"SIGNAL SELL: closed {price:.2f} > offset upper BB {off_upper:.2f} | penetration=${penetration_above:.2f} | mid={mid:.2f} | ema_slope=${ema_slope:.2f} | spread=${spread:.2f}")

                                if spread <= 0.80:
                                    result = place_order(SYMBOL, "SELL", args.lot, sl_price, MAGIC_NUMBER, args.dry_run)
                                    if result:
                                        entry_bar_idx = bar_count
                                        cooldown = COOLDOWN_BARS
                                else:
                                    log(f"  Spread too wide (${spread:.2f}), skipping")

                        elif new_bar and bar_count % 5 == 0:
                            dist_lower = price - off_lower
                            dist_upper = off_upper - price
                            log(f"WAIT: close={price:.2f} | offBB=[{off_lower:.2f}, {off_upper:.2f}] | mid={mid:.2f} | ema_slope=${ema_slope:.2f} | to_lower=${dist_lower:.2f} to_upper=${dist_upper:.2f}")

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
