"""
GP-FX Trading Bot — MetaTrader 5 Live/Demo
============================================
Connects to MT5, fetches live 5-min bars, runs the GP model,
and executes trades with dead-band filtering.

Usage:
    python mt5_live_bot.py                  # default: demo, USDJPY, 0.1 lot
    python mt5_live_bot.py --lot 0.01       # micro lot
    python mt5_live_bot.py --symbol EURUSD  # different pair
    python mt5_live_bot.py --dry-run        # signal only, no orders
"""

import sys
sys.stdout.reconfigure(line_buffering=True)
sys.stderr.reconfigure(line_buffering=True)

import argparse
import time
from datetime import datetime, timezone
from pathlib import Path

import dill
import numpy as np
import MetaTrader5 as mt5

from gp_fast_train import (
    PAIRS, ARG_NAMES, DEAD_BAND, COMMISSION,
    pset, toolbox,
)

# ─────────────────────────────────────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────────────────────────────────────
TIMEFRAME = mt5.TIMEFRAME_M5
BARS_NEEDED = 1          # we only need the latest bar for GP input
SLEEP_SECONDS = 10       # poll interval within a 5-min bar
MAGIC_NUMBER = 314159    # identifies our EA's orders

# Risk management defaults (pips, for JPY pairs 1 pip = 0.01)
DEFAULT_SL_PIPS = 15     # tight stop loss
DEFAULT_TP_PIPS = 10     # quick scalp take profit
DEFAULT_TRAIL_PIPS = 5   # trailing activates after just 5 pips
DEFAULT_TRAIL_STEP = 3   # very tight trail

# Map our column names to MT5 symbols
SYMBOL_MAP = {
    "EURUSD": None,  # filled at runtime from broker suffix
    "GBPUSD": None,
    "AUDUSD": None,
    "USDJPY": None,
}


def log(msg):
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


# ─────────────────────────────────────────────────────────────────────────────
# MT5 helpers
# ─────────────────────────────────────────────────────────────────────────────

def init_mt5():
    """Initialize MT5 connection."""
    if not mt5.initialize():
        log(f"MT5 initialize() failed: {mt5.last_error()}")
        return False

    info = mt5.account_info()
    if info is None:
        log(f"No account info: {mt5.last_error()}")
        return False

    log(f"Connected to MT5")
    log(f"  Account: {info.login}")
    log(f"  Server:  {info.server}")
    log(f"  Balance: {info.balance:.2f} {info.currency}")
    log(f"  Leverage: 1:{info.leverage}")
    log(f"  Trade mode: {'Demo' if info.trade_mode == 0 else 'Real'}")
    return True


def detect_symbol_suffix():
    """Detect broker symbol suffix (e.g. '.a', 'm', etc.)."""
    # Try common suffixes
    for suffix in ["", ".a", "m", ".raw", ".pro", ".std", "_SB", ".r"]:
        test = f"EURUSD{suffix}"
        info = mt5.symbol_info(test)
        if info is not None:
            log(f"Detected symbol suffix: '{suffix}'")
            return suffix

    log("WARNING: Could not detect suffix, trying without suffix")
    return ""


def resolve_symbols(suffix):
    """Resolve our pair names to broker symbol names."""
    for pair in SYMBOL_MAP:
        broker_sym = f"{pair}{suffix}"
        info = mt5.symbol_info(broker_sym)
        if info is None:
            log(f"WARNING: {broker_sym} not found on broker")
            SYMBOL_MAP[pair] = None
        else:
            SYMBOL_MAP[pair] = broker_sym
            # Enable symbol in Market Watch
            if not info.visible:
                mt5.symbol_select(broker_sym, True)


def get_latest_bars():
    """Fetch the latest closed 5-min bar for each pair. Returns dict or None."""
    data = {}
    for pair, broker_sym in SYMBOL_MAP.items():
        if broker_sym is None:
            return None

        rates = mt5.copy_rates_from_pos(broker_sym, TIMEFRAME, 0, 2)
        if rates is None or len(rates) < 2:
            log(f"Failed to get bars for {broker_sym}: {mt5.last_error()}")
            return None

        # Use the second-to-last bar (last closed bar)
        bar = rates[-2]
        data[f"{pair}_Open"] = float(bar["open"])
        data[f"{pair}_High"] = float(bar["high"])
        data[f"{pair}_Low"] = float(bar["low"])
        data[f"{pair}_Close"] = float(bar["close"])

    return data


def get_current_position(symbol, magic):
    """Get net position size for a symbol with our magic number."""
    positions = mt5.positions_get(symbol=symbol)
    if positions is None:
        return 0.0

    net = 0.0
    for pos in positions:
        if pos.magic == magic:
            if pos.type == mt5.ORDER_TYPE_BUY:
                net += pos.volume
            else:
                net -= pos.volume
    return net


def close_position(symbol, magic):
    """Close all positions for a symbol with our magic number."""
    positions = mt5.positions_get(symbol=symbol)
    if positions is None:
        return

    for pos in positions:
        if pos.magic != magic:
            continue

        if pos.type == mt5.ORDER_TYPE_BUY:
            order_type = mt5.ORDER_TYPE_SELL
            price = mt5.symbol_info_tick(symbol).bid
        else:
            order_type = mt5.ORDER_TYPE_BUY
            price = mt5.symbol_info_tick(symbol).ask

        request = {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": symbol,
            "volume": pos.volume,
            "type": order_type,
            "position": pos.ticket,
            "price": price,
            "magic": magic,
            "comment": "GP close",
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": mt5.ORDER_FILLING_IOC,
        }
        result = mt5.order_send(request)
        if result.retcode != mt5.TRADE_RETCODE_DONE:
            log(f"Close failed: {result.retcode} - {result.comment}")
        else:
            log(f"Closed {pos.volume} lot {symbol} (ticket {pos.ticket})")


def send_order(symbol, lot, direction, magic, sl_pips=0, tp_pips=0):
    """
    Send a market order with optional SL/TP in pips.
    direction: 'buy' or 'sell'
    """
    tick = mt5.symbol_info_tick(symbol)
    if tick is None:
        log(f"No tick for {symbol}")
        return False

    if direction == "buy":
        order_type = mt5.ORDER_TYPE_BUY
        price = tick.ask
    else:
        order_type = mt5.ORDER_TYPE_SELL
        price = tick.bid

    request = {
        "action": mt5.TRADE_ACTION_DEAL,
        "symbol": symbol,
        "volume": round(lot, 2),
        "type": order_type,
        "price": price,
        "magic": magic,
        "comment": "GP signal",
        "type_time": mt5.ORDER_TIME_GTC,
        "type_filling": mt5.ORDER_FILLING_IOC,
    }

    # Add SL/TP if provided
    if sl_pips and sl_pips > 0:
        sym_info = mt5.symbol_info(symbol)
        pip_value = sym_info.point * (10 if sym_info.digits in (3, 5) else 1)
        if direction == "buy":
            request["sl"] = round(price - sl_pips * pip_value, sym_info.digits)
            if tp_pips and tp_pips > 0:
                request["tp"] = round(price + tp_pips * pip_value, sym_info.digits)
        else:
            request["sl"] = round(price + sl_pips * pip_value, sym_info.digits)
            if tp_pips and tp_pips > 0:
                request["tp"] = round(price - tp_pips * pip_value, sym_info.digits)

    result = mt5.order_send(request)
    if result.retcode != mt5.TRADE_RETCODE_DONE:
        log(f"Order failed: {result.retcode} - {result.comment}")
        return False

    sl_str = f", SL={request.get('sl', 'none')}" if 'sl' in request else ""
    tp_str = f", TP={request.get('tp', 'none')}" if 'tp' in request else ""
    log(f"ORDER: {direction.upper()} {lot} lot {symbol} @ {price:.5f}{sl_str}{tp_str}")
    return True


def update_trailing_stop(symbol, magic, trail_pips, trail_step):
    """Move SL to lock in profit as price moves in our favour."""
    positions = mt5.positions_get(symbol=symbol)
    if positions is None:
        return

    sym_info = mt5.symbol_info(symbol)
    pip_value = sym_info.point * (10 if sym_info.digits in (3, 5) else 1)
    tick = mt5.symbol_info_tick(symbol)
    if tick is None:
        return

    for pos in positions:
        if pos.magic != magic:
            continue

        if pos.type == mt5.ORDER_TYPE_BUY:
            current_price = tick.bid
            profit_pips = (current_price - pos.price_open) / pip_value
            if profit_pips >= trail_pips:
                # New SL = current price - trail_step pips
                new_sl = round(current_price - trail_step * pip_value, sym_info.digits)
                if new_sl > pos.sl or pos.sl == 0.0:
                    request = {
                        "action": mt5.TRADE_ACTION_SLTP,
                        "symbol": symbol,
                        "position": pos.ticket,
                        "sl": new_sl,
                        "tp": pos.tp,
                    }
                    result = mt5.order_send(request)
                    if result.retcode == mt5.TRADE_RETCODE_DONE:
                        log(f"TRAIL: BUY {symbol} SL moved to {new_sl:.3f} "
                            f"(profit: {profit_pips:.0f} pips)")

        else:  # SELL
            current_price = tick.ask
            profit_pips = (pos.price_open - current_price) / pip_value
            if profit_pips >= trail_pips:
                new_sl = round(current_price + trail_step * pip_value, sym_info.digits)
                if new_sl < pos.sl or pos.sl == 0.0:
                    request = {
                        "action": mt5.TRADE_ACTION_SLTP,
                        "symbol": symbol,
                        "position": pos.ticket,
                        "sl": new_sl,
                        "tp": pos.tp,
                    }
                    result = mt5.order_send(request)
                    if result.retcode == mt5.TRADE_RETCODE_DONE:
                        log(f"TRAIL: SELL {symbol} SL moved to {new_sl:.3f} "
                            f"(profit: {profit_pips:.0f} pips)")


# ─────────────────────────────────────────────────────────────────────────────
# GP Model
# ─────────────────────────────────────────────────────────────────────────────

def load_model(path="best_individual.dill"):
    """Load GP model and compile it."""
    with open(path, "rb") as f:
        model = dill.load(f)
    func = toolbox.compile(expr=model)
    log(f"Model loaded: {path} ({len(model)} nodes)")
    return model, func


def get_gp_signal(func, bar_data):
    """
    Run GP model on one bar of data.
    Returns desired exposure in [-1, 1].
    """
    inputs = [bar_data[name] for name in ARG_NAMES]
    raw = float(func(*inputs))
    if not np.isfinite(raw):
        return 0.0
    return np.clip(raw / 100.0, -1.0, 1.0)


# ─────────────────────────────────────────────────────────────────────────────
# Main loop
# ─────────────────────────────────────────────────────────────────────────────

def run_bot(args):
    # Init MT5
    if not init_mt5():
        sys.exit(1)

    suffix = detect_symbol_suffix()
    resolve_symbols(suffix)

    trade_symbol = SYMBOL_MAP.get(args.symbol)
    if trade_symbol is None:
        log(f"Symbol {args.symbol} not available on broker")
        mt5.shutdown()
        sys.exit(1)

    sym_info = mt5.symbol_info(trade_symbol)
    log(f"Trading: {trade_symbol}")
    log(f"  Lot size: {args.lot}")
    log(f"  Min lot: {sym_info.volume_min}, Max lot: {sym_info.volume_max}")
    log(f"  Point: {sym_info.point}, Digits: {sym_info.digits}")
    log(f"  Dry run: {args.dry_run}")
    log(f"  SL: {args.sl} pips, TP: {args.tp} pips")
    log(f"  Trailing: activate at {args.trail} pips, step {args.trail_step} pips")

    # Load model
    model, func = load_model(args.model)

    current_exposure = 0.0
    last_bar_time = None

    log("\nBot started. Waiting for bars...")

    try:
        while True:
            # Update trailing stop on every poll
            if not args.dry_run and args.trail > 0:
                update_trailing_stop(trade_symbol, MAGIC_NUMBER,
                                     args.trail, args.trail_step)

            # Check if our position was closed by SL/TP — re-enter if signal still active
            if not args.dry_run and current_exposure != 0.0:
                live_pos = get_current_position(trade_symbol, MAGIC_NUMBER)
                if abs(live_pos) < 0.001:
                    # Position was closed (TP/SL hit) — reset and re-evaluate
                    log(f"Position closed by SL/TP, re-evaluating signal...")
                    current_exposure = 0.0

            # Get latest bars
            bar_data = get_latest_bars()
            if bar_data is None:
                time.sleep(SLEEP_SECONDS)
                continue

            # Run GP model on every poll (not just new bars)
            desired_exposure = get_gp_signal(func, bar_data)
            price = bar_data.get(f"{args.symbol}_Close", 0)

            # Need to trade?
            exposure_change = abs(desired_exposure - current_exposure)
            if exposure_change <= DEAD_BAND:
                time.sleep(SLEEP_SECONDS)
                continue

            # Log the trade
            now = datetime.now(timezone.utc)
            old_exposure = current_exposure
            current_exposure = desired_exposure

            log(f"{now:%H:%M:%S} | {price:.5f} | "
                f"signal={desired_exposure:+.3f} | "
                f"old={old_exposure:+.3f} | TRADE")

            if args.dry_run:
                log(f"  [DRY RUN] Would trade {args.lot} lot")
                time.sleep(SLEEP_SECONDS)
                continue

            # Close existing position first, then open new one
            close_position(trade_symbol, MAGIC_NUMBER)

            if abs(current_exposure) > 0.05:
                # Scale lot by exposure magnitude
                trade_lot = round(args.lot * abs(current_exposure), 2)
                trade_lot = max(trade_lot, sym_info.volume_min)

                direction = "buy" if current_exposure > 0 else "sell"
                send_order(trade_symbol, trade_lot, direction, MAGIC_NUMBER,
                           sl_pips=args.sl, tp_pips=args.tp)

            time.sleep(SLEEP_SECONDS)

    except KeyboardInterrupt:
        log("\nShutting down...")
        if not args.dry_run and args.close_on_exit:
            log("Closing all positions...")
            close_position(trade_symbol, MAGIC_NUMBER)
    finally:
        mt5.shutdown()
        log("MT5 disconnected.")


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="GP-FX MT5 Trading Bot")
    parser.add_argument("--symbol", default="USDJPY",
                        choices=PAIRS, help="Pair to trade")
    parser.add_argument("--lot", type=float, default=0.1,
                        help="Base lot size (default: 0.1)")
    parser.add_argument("--model", default="best_individual.dill",
                        help="Path to .dill model file")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print signals only, no orders")
    parser.add_argument("--sl", type=int, default=DEFAULT_SL_PIPS,
                        help=f"Stop loss in pips (default: {DEFAULT_SL_PIPS})")
    parser.add_argument("--tp", type=int, default=DEFAULT_TP_PIPS,
                        help=f"Take profit in pips (default: {DEFAULT_TP_PIPS})")
    parser.add_argument("--trail", type=int, default=DEFAULT_TRAIL_PIPS,
                        help=f"Trailing stop activates after N pips profit (default: {DEFAULT_TRAIL_PIPS})")
    parser.add_argument("--trail-step", type=int, default=DEFAULT_TRAIL_STEP,
                        help=f"Trailing stop distance in pips (default: {DEFAULT_TRAIL_STEP})")
    parser.add_argument("--close-on-exit", action="store_true", default=True,
                        help="Close positions on Ctrl+C (default: True)")
    parser.add_argument("--no-close-on-exit", action="store_false",
                        dest="close_on_exit",
                        help="Leave positions open on exit")

    args = parser.parse_args()
    run_bot(args)
