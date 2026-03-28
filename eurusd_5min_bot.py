"""EURUSD 5min BB Offset SELL-Only Scalper — Live Bot
====================================================
Strategy: BB(20, 2) offset +10, SELL only, 5-pip min penetration
  - Price rises above upper BB by >= 5 pips → SELL
  - Exit at middle BB (current) or 30-pip stop loss
  - Max hold 60 bars (5 hours)

Backtest: +$1,700 over 3 weeks, 67% WR, 1.89 PF, 2.5 trades/day

FTMO Protection:
  - $400 daily loss limit (stops trading for the day)
  - $900 total loss limit (stops trading entirely)

Usage:
    python eurusd_5min_bot.py                  # default: 1.0 lot
    python eurusd_5min_bot.py --lot 0.5        # 0.5 lot
    python eurusd_5min_bot.py --dry-run        # signal only, no orders
"""
import sys
sys.stdout.reconfigure(line_buffering=True)
sys.stderr.reconfigure(line_buffering=True)

import argparse
import time
from datetime import datetime, timezone, date
import numpy as np
import pandas as pd
import MetaTrader5 as mt5
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────────────────────────────────────
SYMBOL = "EURUSD"
BB_LEN = 20
BB_STD = 2
OFFSET = 0              # No offset — pure mean reversion
SL_PIPS = 6             # 6 pip stop loss ($60 at 1.0 lot)
TP_PIPS = 8             # 8 pip take profit ($80 at 1.0 lot)
MIN_PENETRATION = 0     # Enter on BB break
MAX_HOLD = 999          # No max hold — let SL/TP handle exits
POLL_SECONDS = 10       # Check every 10 seconds
MAGIC_NUMBER = 314273
LOG_FILE = "eurusd_5min_bot_log.txt"
COOLDOWN_BARS = 1       # Wait 1 bar after a trade
LOSS_STREAK_LIMIT = 2   # After 2 losses same direction, pause that direction 30 min
LOSS_PAUSE_SECONDS = 1800  # 30 minutes
TRADE_START_HOUR = 0    # Trade 24 hours
TRADE_END_HOUR = 24

# FTMO limits
FTMO_DAILY_LOSS = 400.0   # Stop trading if daily loss >= $400
FTMO_TOTAL_LOSS = 900.0   # Stop trading entirely if total loss >= $900

PIP = 0.0001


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
    """Calculate BB(20,2) with offset. Returns (offset_upper, offset_lower, middle).

    TradingView offset +10 means the BB line is plotted 10 bars to the right.
    So the BB value displayed at bar[i] was computed from bars ending at bar[i-10].
    To replicate: compare current price to BB computed from OFFSET bars ago.

    Standard BB(20,2) — no offset. Pure mean reversion.
    """
    n = len(close_arr)
    if n < BB_LEN:
        return None, None, None

    s = pd.Series(close_arr)
    sma = s.rolling(BB_LEN).mean().values
    std = s.rolling(BB_LEN).std().values

    upper = sma[-1] + BB_STD * std[-1]
    lower = sma[-1] - BB_STD * std[-1]
    middle = sma[-1]

    # Price momentum: change over last 10 bars (faster than BB slope)
    price_momentum = 0
    if n >= 10:
        price_momentum = (close_arr[-1] - close_arr[-10]) / PIP  # in pips

    return upper, lower, middle, price_momentum


# ─────────────────────────────────────────────────────────────────────────────
# Order management
# ─────────────────────────────────────────────────────────────────────────────
def place_sell(lot, sl_price):
    """Place a SELL market order."""
    tick = mt5.symbol_info_tick(SYMBOL)
    if tick is None:
        return None
    price = tick.bid
    tp_price = price - TP_PIPS * PIP
    request = {
        "action": mt5.TRADE_ACTION_DEAL,
        "symbol": SYMBOL,
        "volume": lot,
        "type": mt5.ORDER_TYPE_SELL,
        "price": price,
        "sl": sl_price,
        "tp": tp_price,
        "magic": MAGIC_NUMBER,
        "comment": "BB5m_SELL",
        "type_time": mt5.ORDER_TIME_GTC,
        "type_filling": mt5.ORDER_FILLING_IOC,
    }
    result = mt5.order_send(request)
    return result


def place_buy(lot, sl_price):
    """Place a BUY market order."""
    tick = mt5.symbol_info_tick(SYMBOL)
    if tick is None:
        return None
    price = tick.ask
    tp_price = price + TP_PIPS * PIP
    request = {
        "action": mt5.TRADE_ACTION_DEAL,
        "symbol": SYMBOL,
        "volume": lot,
        "type": mt5.ORDER_TYPE_BUY,
        "price": price,
        "sl": sl_price,
        "tp": tp_price,
        "magic": MAGIC_NUMBER,
        "comment": "BB5m_BUY",
        "type_time": mt5.ORDER_TIME_GTC,
        "type_filling": mt5.ORDER_FILLING_IOC,
    }
    result = mt5.order_send(request)
    return result


def close_position(position):
    """Close an open position."""
    tick = mt5.symbol_info_tick(SYMBOL)
    if tick is None:
        return None
    is_buy = position.type == 0  # 0=BUY, 1=SELL
    price = tick.bid if is_buy else tick.ask
    close_type = mt5.ORDER_TYPE_SELL if is_buy else mt5.ORDER_TYPE_BUY
    request = {
        "action": mt5.TRADE_ACTION_DEAL,
        "symbol": SYMBOL,
        "volume": position.volume,
        "type": close_type,
        "position": position.ticket,
        "price": price,
        "magic": MAGIC_NUMBER,
        "comment": "BB5m_close",
        "type_time": mt5.ORDER_TIME_GTC,
        "type_filling": mt5.ORDER_FILLING_IOC,
    }
    result = mt5.order_send(request)
    return result


# ─────────────────────────────────────────────────────────────────────────────
# Main loop
# ─────────────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lot", type=float, default=1.0)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if not mt5.initialize():
        log("MT5 init failed")
        return

    info = mt5.account_info()
    start_balance = info.balance
    log(f"Connected to MT5")
    log(f"  Account: {info.login}")
    log(f"  Server:  {info.server}")
    log(f"  Balance: {info.balance:.2f} USD")
    log(f"  Mode: {'Demo' if info.trade_mode == 0 else 'Live'}")
    log(f"Symbol: {SYMBOL}")
    log(f"  Lot size: {args.lot}")
    log(f"  Dry run: {args.dry_run}")
    log(f"")
    log(f"BB OFFSET SELL-ONLY SCALPER (5min)")
    log(f"  BB({BB_LEN}, {BB_STD}) — MEAN REVERSION, no offset")
    log(f"  BUY+SELL, min penetration: {MIN_PENETRATION} pips")
    log(f"  SL: {SL_PIPS} pips, max hold: {MAX_HOLD} bars")
    log(f"  FTMO daily limit: ${FTMO_DAILY_LOSS}, total limit: ${FTMO_TOTAL_LOSS}")
    log(f"  Polling every {POLL_SECONDS}s")

    last_bar_time = None
    cooldown_remaining = 0
    daily_pnl = 0.0
    total_pnl = 0.0
    current_date = date.today()
    entry_bar_count = 0  # Track bars since entry
    bar_count = 0        # Total bar counter for logging
    trade_count = 0
    buy_losses_in_row = 0
    sell_losses_in_row = 0
    last_entry_bar = None  # ONE trade per 5-min candle only
    buy_paused_until = 0   # timestamp when BUY resumes
    sell_paused_until = 0  # timestamp when SELL resumes
    win_count = 0

    while True:
        try:
            # Get M5 bars
            rates = mt5.copy_rates_from_pos(SYMBOL, mt5.TIMEFRAME_M5, 0, BB_LEN + OFFSET + 5)
            if rates is None or len(rates) < BB_LEN + OFFSET:
                time.sleep(POLL_SECONDS)
                continue

            df = pd.DataFrame(rates)
            bar_time = pd.to_datetime(df['time'].iloc[-1], unit='s', utc=True)

            # Track new bars for cooldown/logging
            new_bar = False
            if bar_time != last_bar_time:
                last_bar_time = bar_time
                bar_count += 1
                new_bar = True
                if cooldown_remaining > 0:
                    cooldown_remaining -= 1

            # Reset daily PnL at day change
            today = date.today()
            if today != current_date:
                log(f"--- NEW DAY: {today} | Yesterday PnL: ${daily_pnl:.2f} | Total: ${total_pnl:.2f} ---")
                daily_pnl = 0.0
                current_date = today

            # FTMO protection
            if total_pnl <= -FTMO_TOTAL_LOSS:
                log(f"FTMO TOTAL LOSS LIMIT: ${total_pnl:.2f} — BOT STOPPED")
                break
            if daily_pnl <= -FTMO_DAILY_LOSS:
                log(f"FTMO DAILY LIMIT: ${daily_pnl:.2f} — waiting for new day")
                time.sleep(60)
                continue

            close_arr = df['close'].values

            # Use LIVE tick price for entries, not bar close
            tick = mt5.symbol_info_tick(SYMBOL)
            if tick is None:
                time.sleep(POLL_SECONDS)
                continue
            price = tick.bid  # live price

            # Calculate BB on closed bars (exclude current forming bar)
            result = calc_bb(close_arr[:-1])
            if result[0] is None:
                time.sleep(POLL_SECONDS)
                continue
            bb_upper, bb_lower, middle, price_mom = result
            if bb_upper is None:
                time.sleep(POLL_SECONDS)
                continue

            # Get spread
            tick = mt5.symbol_info_tick(SYMBOL)
            spread = (tick.ask - tick.bid) if tick else 0.00015
            spread_pips = spread / PIP

            # Check for open position
            positions = mt5.positions_get(symbol=SYMBOL, magic=MAGIC_NUMBER)
            has_position = positions is not None and len(positions) > 0

            if has_position:
                pos = positions[0]
                entry_bar_count += 1
                is_buy = pos.type == 0
                if is_buy:
                    unrealized_pips = (price - pos.price_open) / PIP
                else:
                    unrealized_pips = (pos.price_open - price) / PIP
                unrealized_usd = pos.profit

                # Check exit conditions
                exit_reason = None

                # SL check (MT5 handles this but check manually too)
                if unrealized_pips <= -SL_PIPS:
                    exit_reason = "SL"
                # Exit at middle BB
                elif is_buy and price >= middle:
                    exit_reason = "MID_BB"
                elif not is_buy and price <= middle:
                    exit_reason = "MID_BB"
                # Max hold
                elif entry_bar_count >= MAX_HOLD:
                    exit_reason = "MAX_HOLD"

                if exit_reason:
                    if not args.dry_run:
                        result = close_position(pos)
                        if result and result.retcode == mt5.TRADE_ACTION_DEAL or (result and result.retcode == 10009):
                            pnl = result.profit if hasattr(result, 'profit') else unrealized_usd
                            # Get actual PnL from account
                            new_info = mt5.account_info()
                            actual_pnl = unrealized_usd
                            daily_pnl += actual_pnl
                            total_pnl += actual_pnl
                            trade_count += 1
                            if actual_pnl > 0:
                                win_count += 1
                                buy_losses_in_row = 0
                                sell_losses_in_row = 0
                            else:
                                if is_buy:
                                    buy_losses_in_row += 1
                                    sell_losses_in_row = 0
                                    if buy_losses_in_row >= LOSS_STREAK_LIMIT:
                                        buy_paused_until = time.time() + LOSS_PAUSE_SECONDS
                                        log(f"  BUY PAUSED for 30 min ({buy_losses_in_row} losses in a row)")
                                else:
                                    sell_losses_in_row += 1
                                    buy_losses_in_row = 0
                                    if sell_losses_in_row >= LOSS_STREAK_LIMIT:
                                        sell_paused_until = time.time() + LOSS_PAUSE_SECONDS
                                        log(f"  SELL PAUSED for 30 min ({sell_losses_in_row} losses in a row)")
                            log(f"EXIT {'BUY' if is_buy else 'SELL'} ({exit_reason}): price {price:.5f} | PnL=${actual_pnl:.2f} | bars={entry_bar_count}")
                            log(f"  CLOSE OK: ticket={pos.ticket} | Daily: ${daily_pnl:.2f} | Total: ${total_pnl:.2f} | W/L: {win_count}/{trade_count}")
                        else:
                            log(f"CLOSE FAILED: {result}")
                    else:
                        log(f"[DRY] EXIT SELL ({exit_reason}): price {price:.5f} | ~pips={unrealized_pips:.1f}")

                    cooldown_remaining = COOLDOWN_BARS
                    entry_bar_count = 0
                else:
                    # Log position status every 5 bars
                    if entry_bar_count % 5 == 0:
                        log(f"HOLDING SELL: entry={pos.price_open:.5f} now={price:.5f} pips={unrealized_pips:.1f} PnL=${unrealized_usd:.2f} bars={entry_bar_count} mid={middle:.5f}")
            else:
                # No position — look for entry
                if cooldown_remaining > 0:
                    cooldown_remaining -= 1
                    penetration = (price - bb_upper) / PIP
                    log(f"COOLDOWN: {cooldown_remaining} bars | close={price:.5f} | offBB_upper={bb_upper:.5f} | pen={penetration:.1f}p")
                    continue

                pen_above = (price - bb_upper) / PIP  # positive = above upper BB
                pen_below = (bb_lower - price) / PIP  # positive = below lower BB

                # Time filter — only trade during London/NY session
                current_hour = datetime.now(timezone.utc).hour
                if current_hour < TRADE_START_HOUR or current_hour >= TRADE_END_HOUR:
                    if bar_count % 10 == 0:
                        log(f"OUTSIDE HOURS ({current_hour:02d}:00 UTC, need {TRADE_START_HOUR:02d}-{TRADE_END_HOUR:02d}) | close={price:.5f} | pen_up={pen_above:.1f}p pen_dn={pen_below:.1f}p")
                    continue

                # ONE TRADE PER 5-MIN CANDLE
                if bar_time == last_entry_bar:
                    continue

                if pen_above >= MIN_PENETRATION:
                    # SELL signal — price above upper BB
                    if price_mom > 5.0:
                        log(f"SKIP SELL: price rising {price_mom:.1f}p in last 10 bars — uptrend")
                        continue
                    if time.time() < sell_paused_until:
                        log(f"SKIP SELL: paused after {sell_losses_in_row} losses (resumes in {int(sell_paused_until - time.time())}s)")
                        continue
                    if spread_pips > 2.5:
                        log(f"SKIP SELL: spread too wide {spread_pips:.1f} pips")
                        continue

                    sl_price = price + SL_PIPS * PIP + spread
                    if not args.dry_run:
                        result = place_sell(args.lot, sl_price)
                        if result and result.retcode == 10009:
                            entry_bar_count = 0
                            last_entry_bar = bar_time
                            log(f"SIGNAL SELL: close={price:.5f} > upper BB {bb_upper:.5f} by {pen_above:.1f}p | mid={middle:.5f} | mom={price_mom:.1f}p | spread={spread_pips:.1f}p")
                            log(f"  ORDER OK: ticket={result.order} SL={sl_price:.5f}")
                        else:
                            log(f"ORDER FAILED: {result}")
                    else:
                        log(f"[DRY] SIGNAL SELL: close={price:.5f} > upper BB {bb_upper:.5f} by {pen_above:.1f}p | mid={middle:.5f}")

                elif pen_below >= MIN_PENETRATION:
                    # BUY signal — price below lower BB
                    if price_mom < -5.0:
                        log(f"SKIP BUY: price falling {price_mom:.1f}p in last 10 bars — downtrend")
                        continue
                    if time.time() < buy_paused_until:
                        log(f"SKIP BUY: paused after {buy_losses_in_row} losses (resumes in {int(buy_paused_until - time.time())}s)")
                        continue
                    if spread_pips > 2.5:
                        log(f"SKIP BUY: spread too wide {spread_pips:.1f} pips")
                        continue

                    sl_price = price - SL_PIPS * PIP - spread
                    if not args.dry_run:
                        result = place_buy(args.lot, sl_price)
                        if result and result.retcode == 10009:
                            entry_bar_count = 0
                            last_entry_bar = bar_time
                            log(f"SIGNAL BUY: close={price:.5f} < lower BB {bb_lower:.5f} by {pen_below:.1f}p | mid={middle:.5f} | mom={price_mom:.1f}p | spread={spread_pips:.1f}p")
                            log(f"  ORDER OK: ticket={result.order} SL={sl_price:.5f}")
                        else:
                            log(f"ORDER FAILED: {result}")
                    else:
                        log(f"[DRY] SIGNAL BUY: close={price:.5f} < lower BB {bb_lower:.5f} by {pen_below:.1f}p | mid={middle:.5f}")
                else:
                    log(f"5MIN [{bar_time}] WAIT | close={price:.5f} | offBB=[{bb_lower:.5f}, {bb_upper:.5f}] | mid={middle:.5f} | pen_up={pen_above:.1f}p pen_dn={pen_below:.1f}p | spread={spread_pips:.1f}p")

            time.sleep(POLL_SECONDS)

        except KeyboardInterrupt:
            log("Interrupted by user")
            break
        except Exception as e:
            log(f"ERROR: {e}")
            time.sleep(30)
            try:
                mt5.initialize()
            except:
                pass

    # Final stats
    log(f"")
    log(f"=== SESSION SUMMARY ===")
    log(f"  Trades: {trade_count}")
    log(f"  Wins: {win_count}")
    log(f"  Win rate: {win_count/trade_count*100:.1f}%" if trade_count > 0 else "  Win rate: N/A")
    log(f"  Total PnL: ${total_pnl:.2f}")
    log(f"  Daily PnL: ${daily_pnl:.2f}")
    mt5.shutdown()


if __name__ == "__main__":
    main()
