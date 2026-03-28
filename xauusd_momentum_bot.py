"""XAUUSD BB Momentum Bot — Trade WITH the breakout
====================================================
Price breaks BELOW offset lower BB → SELL (momentum down)
Price breaks ABOVE offset upper BB → BUY (momentum up)
TP = $4, SL = $8 (let winners run, cut losers)
Trailing stop: once $2 in profit, trail at $2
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

SYMBOL = "XAUUSD"
BB_LEN = 20
BB_STD = 2
OFFSET = 10
TP_DOLLARS = 4.0
SL_DOLLARS = 8.0
TRAIL_ACTIVATE = 2.0   # Start trailing after $2 profit
TRAIL_DISTANCE = 2.0   # Trail $2 behind
MIN_PENETRATION = 3.0
MAX_HOLD = 45
POLL_SECONDS = 3
MAGIC_NUMBER = 314273
COOLDOWN_BARS = 2
LOG_FILE = "xauusd_momentum_bot_log.txt"


def log(msg):
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def calc_bb(close_arr):
    n = len(close_arr)
    if n < BB_LEN + OFFSET:
        return None, None, None
    sma = pd.Series(close_arr).rolling(BB_LEN).mean().values
    std = pd.Series(close_arr).rolling(BB_LEN).std().values
    upper = sma + BB_STD * std
    lower = sma - BB_STD * std
    off_upper = np.full(n, np.nan)
    off_lower = np.full(n, np.nan)
    off_upper[OFFSET:] = upper[:-OFFSET]
    off_lower[OFFSET:] = lower[:-OFFSET]
    return off_upper, off_lower, sma


def get_my_position(symbol, magic):
    positions = mt5.positions_get(symbol=symbol)
    if positions:
        for p in positions:
            if p.magic == magic:
                return p
    return None


def place_order(symbol, direction, lot, sl_price, tp_price, magic, dry_run=False):
    tick = mt5.symbol_info_tick(symbol)
    if tick is None:
        return None
    if direction == "BUY":
        price = tick.ask
        order_type = mt5.ORDER_TYPE_BUY
    else:
        price = tick.bid
        order_type = mt5.ORDER_TYPE_SELL
    spread = tick.ask - tick.bid
    log(f"ORDER: {direction} {lot} lot {symbol} @ {price:.2f} SL={sl_price:.2f} TP={tp_price:.2f} (spread: ${spread:.2f})")
    if dry_run:
        log("  (DRY RUN)")
        return "dry_run"
    request = {
        "action": mt5.TRADE_ACTION_DEAL,
        "symbol": symbol,
        "volume": lot,
        "type": order_type,
        "price": price,
        "sl": sl_price,
        "tp": tp_price,
        "magic": magic,
        "comment": "BB momentum",
        "type_time": mt5.ORDER_TIME_GTC,
        "type_filling": mt5.ORDER_FILLING_IOC,
    }
    result = mt5.order_send(request)
    if result is None or result.retcode != mt5.TRADE_RETCODE_DONE:
        log(f"  ORDER FAILED: {result}")
        return None
    log(f"  ORDER OK: ticket={result.order}")
    return result


def modify_sl(position, new_sl):
    """Move the stop loss (trailing stop)."""
    request = {
        "action": mt5.TRADE_ACTION_SLTP,
        "symbol": position.symbol,
        "position": position.ticket,
        "sl": new_sl,
        "tp": position.tp,
        "magic": MAGIC_NUMBER,
    }
    result = mt5.order_send(request)
    if result and result.retcode == mt5.TRADE_RETCODE_DONE:
        return True
    return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lot", type=float, default=0.1)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if not mt5.initialize():
        log("MT5 init failed")
        return

    info = mt5.account_info()
    log(f"Connected to MT5")
    log(f"  Account: {info.login}")
    log(f"  Server:  {info.server}")
    log(f"  Balance: {info.balance:.2f} USD")
    log(f"Symbol: {SYMBOL}")
    log(f"  Lot: {args.lot}, Dry run: {args.dry_run}")
    log(f"")
    log(f"BB MOMENTUM BOT (trade WITH breakout)")
    log(f"  BB({BB_LEN},{BB_STD}) offset +{OFFSET}")
    log(f"  TP=${TP_DOLLARS} SL=${SL_DOLLARS} Trail={TRAIL_ACTIVATE}/{TRAIL_DISTANCE}")
    log(f"  Min penetration: ${MIN_PENETRATION}")
    log(f"  Polling every {POLL_SECONDS}s")

    last_bar = None
    bar_count = 0
    cooldown = 0
    entry_bar = 0
    best_pnl = 0

    try:
        while True:
            try:
                rates = mt5.copy_rates_from_pos(SYMBOL, mt5.TIMEFRAME_M1, 0, 200)
                if rates is None or len(rates) < BB_LEN + OFFSET + 5:
                    time.sleep(POLL_SECONDS)
                    continue

                df = pd.DataFrame(rates)
                df['time'] = pd.to_datetime(df['time'], unit='s', utc=True)
                close = df['close'].values
                current_bar = df['time'].iloc[-1]

                new_bar = False
                if current_bar != last_bar:
                    last_bar = current_bar
                    bar_count += 1
                    new_bar = True
                    if cooldown > 0:
                        cooldown -= 1

                # BB on closed bars
                closed = close[:-1]
                off_upper, off_lower, middle = calc_bb(closed)
                if off_upper is None:
                    time.sleep(POLL_SECONDS)
                    continue

                price = closed[-1]
                off_up = off_upper[-1]
                off_low = off_lower[-1]
                mid = middle[-1]
                live_price = close[-1]

                if np.isnan(off_up) or np.isnan(off_low):
                    time.sleep(POLL_SECONDS)
                    continue

                pos = get_my_position(SYMBOL, MAGIC_NUMBER)

                if pos is not None:
                    # Trailing stop management
                    bars_held = bar_count - entry_bar
                    pnl = pos.profit
                    pnl_dollars = (live_price - pos.price_open) if pos.type == mt5.ORDER_TYPE_BUY else (pos.price_open - live_price)

                    if pnl_dollars > best_pnl:
                        best_pnl = pnl_dollars

                    # Trailing stop
                    if pnl_dollars >= TRAIL_ACTIVATE:
                        if pos.type == mt5.ORDER_TYPE_BUY:
                            new_sl = live_price - TRAIL_DISTANCE
                            if new_sl > pos.sl:
                                log(f"TRAIL BUY: moving SL {pos.sl:.2f} → {new_sl:.2f} | PnL=${pnl:.2f}")
                                modify_sl(pos, new_sl)
                        else:
                            new_sl = live_price + TRAIL_DISTANCE
                            if new_sl < pos.sl:
                                log(f"TRAIL SELL: moving SL {pos.sl:.2f} → {new_sl:.2f} | PnL=${pnl:.2f}")
                                modify_sl(pos, new_sl)

                    # Max hold exit
                    if bars_held >= MAX_HOLD:
                        log(f"EXIT: max hold {MAX_HOLD} bars | PnL=${pnl:.2f}")
                        tick = mt5.symbol_info_tick(SYMBOL)
                        if pos.type == mt5.ORDER_TYPE_BUY:
                            close_price = tick.bid
                            close_type = mt5.ORDER_TYPE_SELL
                        else:
                            close_price = tick.ask
                            close_type = mt5.ORDER_TYPE_BUY
                        request = {
                            "action": mt5.TRADE_ACTION_DEAL,
                            "symbol": SYMBOL,
                            "volume": pos.volume,
                            "type": close_type,
                            "position": pos.ticket,
                            "price": close_price,
                            "magic": MAGIC_NUMBER,
                            "comment": "BB mom close",
                            "type_time": mt5.ORDER_TIME_GTC,
                            "type_filling": mt5.ORDER_FILLING_IOC,
                        }
                        mt5.order_send(request)
                        cooldown = COOLDOWN_BARS
                        best_pnl = 0

                else:
                    best_pnl = 0
                    if new_bar and cooldown == 0:
                        tick = mt5.symbol_info_tick(SYMBOL)
                        spread = (tick.ask - tick.bid) if tick else 99

                        pen_below = off_low - price
                        pen_above = price - off_up

                        # Price breaks BELOW lower BB → SELL (momentum down)
                        if pen_below >= MIN_PENETRATION:
                            sl_price = tick.bid + SL_DOLLARS
                            tp_price = tick.bid - TP_DOLLARS
                            log(f"SIGNAL SELL: closed {price:.2f} broke below BB {off_low:.2f} by ${pen_below:.2f} | spread=${spread:.2f}")
                            if spread <= 0.80:
                                result = place_order(SYMBOL, "SELL", args.lot, sl_price, tp_price, MAGIC_NUMBER, args.dry_run)
                                if result:
                                    entry_bar = bar_count
                                    cooldown = COOLDOWN_BARS
                            else:
                                log(f"  Spread too wide ${spread:.2f}")

                        # Price breaks ABOVE upper BB → BUY (momentum up)
                        elif pen_above >= MIN_PENETRATION:
                            sl_price = tick.ask - SL_DOLLARS
                            tp_price = tick.ask + TP_DOLLARS
                            log(f"SIGNAL BUY: closed {price:.2f} broke above BB {off_up:.2f} by ${pen_above:.2f} | spread=${spread:.2f}")
                            if spread <= 0.80:
                                result = place_order(SYMBOL, "BUY", args.lot, sl_price, tp_price, MAGIC_NUMBER, args.dry_run)
                                if result:
                                    entry_bar = bar_count
                                    cooldown = COOLDOWN_BARS
                            else:
                                log(f"  Spread too wide ${spread:.2f}")

                        elif new_bar and bar_count % 5 == 0:
                            log(f"WAIT: close={price:.2f} | offBB=[{off_low:.2f},{off_up:.2f}] | pen_below=${pen_below:.2f} pen_above=${pen_above:.2f}")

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
        log("Stopped")
    finally:
        mt5.shutdown()
        log("Disconnected")


if __name__ == "__main__":
    main()
