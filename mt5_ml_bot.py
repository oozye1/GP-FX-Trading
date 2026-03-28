"""
ML Scalper Bot v6 — MetaTrader 5 Live/Demo
=============================================
BB Context Model: Bollinger Band position, width dynamics,
arrival speed, band walk, candle conviction.

Usage:
    python mt5_ml_bot.py                  # default: 0.1 lot
    python mt5_ml_bot.py --lot 1.0        # 1 lot
    python mt5_ml_bot.py --dry-run        # signal only, no orders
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
TIMEFRAME = mt5.TIMEFRAME_M5
BARS_NEEDED = 200        # BB only needs ~100 bars
POLL_SECONDS = 15
MAGIC_NUMBER = 271828
BAR_MINUTES = 5

LOG_FILE = "mt5_ml_bot_log.txt"


def log(msg):
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(line + "\n")


# ─────────────────────────────────────────────────────────────────────────────
# MT5 helpers
# ─────────────────────────────────────────────────────────────────────────────
def init_mt5():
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
    log(f"  Mode: {'Demo' if info.trade_mode == 0 else 'Real'}")
    return True


def detect_symbol(base="EURUSD"):
    for suffix in ["", ".a", "m", ".raw", ".pro", ".std", "_SB", ".r", ".e", ".z"]:
        test = f"{base}{suffix}"
        info = mt5.symbol_info(test)
        if info is not None:
            if not info.visible:
                mt5.symbol_select(test, True)
            log(f"Symbol: {test} (suffix='{suffix}')")
            return test
    log(f"ERROR: Cannot find {base} on broker")
    return None


def get_pip_value(symbol):
    info = mt5.symbol_info(symbol)
    return info.point * (10 if info.digits in (3, 5) else 1)


def get_current_position(symbol):
    positions = mt5.positions_get(symbol=symbol)
    if positions is None:
        return 0, None
    for pos in positions:
        if pos.magic == MAGIC_NUMBER:
            direction = 1 if pos.type == mt5.ORDER_TYPE_BUY else -1
            return direction, pos
    return 0, None


def close_position(symbol):
    positions = mt5.positions_get(symbol=symbol)
    if positions is None:
        return
    for pos in positions:
        if pos.magic != MAGIC_NUMBER:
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
            "magic": MAGIC_NUMBER,
            "comment": "ML close",
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": mt5.ORDER_FILLING_IOC,
        }
        result = mt5.order_send(request)
        if result.retcode != mt5.TRADE_RETCODE_DONE:
            log(f"Close failed: {result.retcode} - {result.comment}")
        else:
            pnl = pos.profit
            log(f"CLOSED {pos.volume} lot (ticket {pos.ticket}) PnL: ${pnl:.2f}")


def send_order(symbol, lot, direction, tp_pips, sl_pips):
    tick = mt5.symbol_info_tick(symbol)
    sym_info = mt5.symbol_info(symbol)
    if tick is None or sym_info is None:
        log(f"No tick/info for {symbol}")
        return False

    pip_val = get_pip_value(symbol)

    if direction == "buy":
        order_type = mt5.ORDER_TYPE_BUY
        price = tick.ask
        sl = round(price - sl_pips * pip_val, sym_info.digits) if sl_pips else 0
        tp = round(price + tp_pips * pip_val, sym_info.digits) if tp_pips else 0
    else:
        order_type = mt5.ORDER_TYPE_SELL
        price = tick.bid
        sl = round(price + sl_pips * pip_val, sym_info.digits) if sl_pips else 0
        tp = round(price - tp_pips * pip_val, sym_info.digits) if tp_pips else 0

    request = {
        "action": mt5.TRADE_ACTION_DEAL,
        "symbol": symbol,
        "volume": round(lot, 2),
        "type": order_type,
        "price": price,
        "sl": sl,
        "tp": tp,
        "magic": MAGIC_NUMBER,
        "comment": "ML scalp v6",
        "type_time": mt5.ORDER_TIME_GTC,
        "type_filling": mt5.ORDER_FILLING_IOC,
    }

    result = mt5.order_send(request)
    if result.retcode != mt5.TRADE_RETCODE_DONE:
        log(f"Order FAILED: {result.retcode} - {result.comment}")
        return False

    spread = (tick.ask - tick.bid) / pip_val
    log(f"ORDER: {direction.upper()} {lot} lot {symbol} @ {price:.5f} "
        f"SL={sl:.5f} TP={tp:.5f} (spread: {spread:.1f}p)")
    return True


# ─────────────────────────────────────────────────────────────────────────────
# Feature engineering v6 — BB Context (must match eurusd_ml_v6.py exactly)
# ─────────────────────────────────────────────────────────────────────────────
def build_features_live(df):
    o, h, l, c = df["Open"].values, df["High"].values, df["Low"].values, df["Close"].values
    n = len(df)
    features = {}

    # BB POSITION
    for period in [20, 30]:
        sma = pd.Series(c).rolling(period).mean().values
        std = pd.Series(c).rolling(period).std().values
        upper = sma + 2 * std
        lower = sma - 2 * std
        band_width = upper - lower
        bw_safe = np.where(band_width > 0, band_width, PIP)
        features[f"bb_pos_{period}"] = (c - lower) / bw_safe
        features[f"dist_upper_bb_{period}"] = (c - upper) / PIP
        features[f"dist_lower_bb_{period}"] = (c - lower) / PIP
        bb_width_pips = band_width / PIP
        features[f"bb_width_{period}"] = bb_width_pips
        features[f"bb_width_roc_{period}"] = bb_width_pips - np.roll(bb_width_pips, 3)
        bw_avg = pd.Series(bb_width_pips).rolling(96).mean().values
        features[f"bb_width_vs_avg_{period}"] = bb_width_pips / np.where(bw_avg > 0, bw_avg, 1)
        bw_min = pd.Series(bb_width_pips).rolling(96).min().values
        bw_max = pd.Series(bb_width_pips).rolling(96).max().values
        bw_range = bw_max - bw_min
        features[f"bb_squeeze_{period}"] = (bb_width_pips - bw_min) / np.where(bw_range > 0, bw_range, 1)

    # HOW DID PRICE GET HERE
    for lookback in [3, 6, 12]:
        features[f"move_speed_{lookback}"] = (c - np.roll(c, lookback)) / PIP
    bar_changes = np.diff(c, prepend=c[0]) / PIP
    for lookback in [6, 12]:
        features[f"move_smoothness_{lookback}"] = pd.Series(bar_changes).rolling(lookback).std().values

    body = c - o
    dirs = np.sign(body)
    consec = np.zeros(n)
    for i in range(1, n):
        if dirs[i] == dirs[i-1] and dirs[i] != 0:
            consec[i] = consec[i-1] + np.sign(dirs[i])
        else:
            consec[i] = dirs[i]
    features["consec_direction"] = consec

    # BAND WALK
    sma20 = pd.Series(c).rolling(20).mean().values
    std20 = pd.Series(c).rolling(20).std().values
    upper20 = sma20 + 2 * std20
    lower20 = sma20 - 2 * std20
    bw20 = upper20 - lower20
    bw20_safe = np.where(bw20 > 0, bw20, PIP)
    in_upper_zone = ((c - sma20) / bw20_safe > 0.3).astype(float)
    in_lower_zone = ((sma20 - c) / bw20_safe > 0.3).astype(float)
    for window in [4, 8]:
        features[f"upper_walk_{window}"] = pd.Series(in_upper_zone).rolling(window).sum().values
        features[f"lower_walk_{window}"] = pd.Series(in_lower_zone).rolling(window).sum().values

    # CANDLE CHARACTER
    rng = h - l
    rng_safe = np.where(rng > 0, rng, PIP)
    body_ratio = np.abs(body) / rng_safe
    features["body_ratio"] = body_ratio
    features["direction"] = dirs
    for window in [3, 6]:
        features[f"avg_conviction_{window}"] = pd.Series(body_ratio).rolling(window).mean().values
        features[f"avg_body_dir_{window}"] = pd.Series(body / rng_safe).rolling(window).mean().values
    features["rejection_up"] = (h - np.maximum(o, c)) / rng_safe
    features["rejection_down"] = (np.minimum(o, c) - l) / rng_safe
    avg_range = pd.Series(rng).rolling(24).mean().values
    features["bar_size_vs_avg"] = rng / np.where(avg_range > 0, avg_range, PIP)

    # MOMENTUM CONTEXT
    ema20 = pd.Series(c).ewm(span=20).mean().values
    ema50 = pd.Series(c).ewm(span=50).mean().values
    features["dist_ema20"] = (c - ema20) / PIP
    features["dist_ema50"] = (c - ema50) / PIP
    features["ema_trend"] = (ema20 - ema50) / PIP

    delta = np.diff(c, prepend=c[0])
    gain = np.where(delta > 0, delta, 0.0)
    loss = np.where(delta < 0, -delta, 0.0)
    ag = pd.Series(gain).rolling(14).mean().values
    al = pd.Series(loss).rolling(14).mean().values
    rs = ag / np.where(al > 0, al, 1e-10)
    features["rsi_14"] = 100 - 100 / (1 + rs)

    # TIME
    hours = df.index.hour
    features["hour_sin"] = np.sin(2 * np.pi * hours.values / 24)
    features["hour_cos"] = np.cos(2 * np.pi * hours.values / 24)

    feat_df = pd.DataFrame(features, index=df.index)
    feat_df = feat_df.replace([np.inf, -np.inf], np.nan).fillna(0)
    return feat_df


# ─────────────────────────────────────────────────────────────────────────────
# Model loading & prediction (v5 LGB+XGB ensemble)
# ─────────────────────────────────────────────────────────────────────────────
def load_model(path):
    with open(path, "rb") as f:
        data = dill.load(f)

    feature_names = data["feature_names"]
    config = data["config"]
    tp = config["tp"]
    sl = config["sl"]
    conf = config["conf"]
    version = data.get("version", "unknown")

    models = {
        "version": version,
        "feature_names": feature_names,
        "lgb_long": data["lgb_long"],
        "lgb_short": data["lgb_short"],
        "xgb_long": data["xgb_long"],
        "xgb_short": data["xgb_short"],
    }

    log(f"Model loaded: {path} ({version})")
    log(f"  LightGBM + XGBoost ensemble")
    log(f"  Features: {len(feature_names)}")
    log(f"  Config: TP={tp} SL={sl} conf={conf}")

    return models, tp, sl, conf


def get_signal(models, feat_df, conf_threshold):
    feature_names = models["feature_names"]

    latest = feat_df.iloc[-1:]

    # Ensure all required features exist
    missing = [f for f in feature_names if f not in feat_df.columns]
    if missing:
        log(f"  WARNING: Missing {len(missing)} features: {missing[:5]}...")
        return "hold", 0.0, 0.0

    X = latest[feature_names].values
    if np.any(np.isnan(X)):
        return "hold", 0.0, 0.0

    # LightGBM
    lp_lgb = models["lgb_long"].predict_proba(X)[0, 1]
    sp_lgb = models["lgb_short"].predict_proba(X)[0, 1]

    # XGBoost
    lp_xgb = models["xgb_long"].predict_proba(X)[0, 1]
    sp_xgb = models["xgb_short"].predict_proba(X)[0, 1]

    # 50/50 ensemble
    long_prob = 0.5 * lp_lgb + 0.5 * lp_xgb
    short_prob = 0.5 * sp_lgb + 0.5 * sp_xgb

    if long_prob > conf_threshold and long_prob > short_prob:
        return "buy", long_prob, short_prob
    elif short_prob > conf_threshold and short_prob > long_prob:
        return "sell", short_prob, long_prob
    else:
        return "hold", long_prob, short_prob


# ─────────────────────────────────────────────────────────────────────────────
# Main loop
# ─────────────────────────────────────────────────────────────────────────────
def run_bot(args):
    if not init_mt5():
        sys.exit(1)

    trade_symbol = detect_symbol(SYMBOL)
    if trade_symbol is None:
        mt5.shutdown()
        sys.exit(1)

    sym_info = mt5.symbol_info(trade_symbol)
    pip_val = get_pip_value(trade_symbol)
    log(f"  Lot size: {args.lot}")
    log(f"  Digits: {sym_info.digits}, Point: {sym_info.point}")
    log(f"  Dry run: {args.dry_run}")

    models, tp_pips, sl_pips, conf = load_model(args.model)
    max_hold = 24

    if args.tp: tp_pips = args.tp
    if args.sl: sl_pips = args.sl

    log(f"  Trading: TP={tp_pips} SL={sl_pips} conf={conf}")
    log(f"  Max hold: {max_hold} bars ({max_hold * 5} min)")

    last_bar_time = None
    entry_bar_time = None
    bars_in_trade = 0
    trades_today = 0
    cooldown_bars = 0
    total_trades = 0

    log(f"\nBot started. Trading 24hrs whenever market is open.")
    log(f"Bars needed: {BARS_NEEDED} (BB context features)")

    try:
        while True:
            time.sleep(POLL_SECONDS)

            try:
                rates = mt5.copy_rates_from_pos(trade_symbol, TIMEFRAME, 0, BARS_NEEDED)
                if rates is None or len(rates) < 200:
                    continue

                df = pd.DataFrame(rates)
                df["time"] = pd.to_datetime(df["time"], unit="s", utc=True)
                df = df.set_index("time")
                df = df.rename(columns={"open": "Open", "high": "High", "low": "Low", "close": "Close"})

                current_bar_time = df.index[-1]

                if current_bar_time == last_bar_time:
                    continue
                last_bar_time = current_bar_time

                price = df["Close"].iloc[-1]
                log(f"New bar: {current_bar_time} | Close={price:.5f}")

                # Build features
                log(f"  Building features ({len(df)} bars)...")
                feat_df = build_features_live(df)
                log(f"  Features built: {feat_df.shape}")

                # Cooldown
                if cooldown_bars > 0:
                    cooldown_bars -= 1
                    pos_dir, pos = get_current_position(trade_symbol)
                    if pos_dir != 0:
                        bars_in_trade += 1
                        if bars_in_trade >= max_hold:
                            log(f"MAX HOLD reached, closing")
                            close_position(trade_symbol)
                            bars_in_trade = 0
                            cooldown_bars = 2
                    continue

                # Get signal
                signal, prob_main, prob_other = get_signal(models, feat_df, conf)

                pos_dir, pos = get_current_position(trade_symbol)

                if pos_dir != 0:
                    bars_in_trade += 1

                    # Check if SL/TP already closed it
                    live_dir, live_pos = get_current_position(trade_symbol)
                    if live_dir == 0:
                        log(f"Position closed by SL/TP")
                        bars_in_trade = 0
                        cooldown_bars = 2
                        continue

                    if bars_in_trade >= max_hold:
                        log(f"MAX HOLD ({max_hold} bars), closing")
                        close_position(trade_symbol)
                        bars_in_trade = 0
                        cooldown_bars = 2
                        continue

                    if bars_in_trade % 4 == 0:
                        dir_str = "LONG" if pos_dir > 0 else "SHORT"
                        unrealised = pos.profit if pos else 0
                        log(f"  In {dir_str} for {bars_in_trade} bars, PnL: ${unrealised:.2f}")

                else:
                    if signal in ("buy", "sell"):
                        tick = mt5.symbol_info_tick(trade_symbol)
                        spread = (tick.ask - tick.bid) / pip_val if tick else 0

                        log(f"SIGNAL: {signal.upper()} | conf={prob_main:.3f} vs {prob_other:.3f} | "
                            f"price={price:.5f} | spread={spread:.1f}p")

                        if args.dry_run:
                            log(f"  [DRY RUN] Would {signal} {args.lot} lot")
                        else:
                            success = send_order(trade_symbol, args.lot, signal, tp_pips, sl_pips)
                            if success:
                                bars_in_trade = 0
                                total_trades += 1
                                trades_today += 1
                    else:
                        pass  # no signal, stay quiet

            except Exception as inner_e:
                import traceback
                log(f"ERROR in loop: {inner_e}")
                log(traceback.format_exc())
                time.sleep(5)

    except KeyboardInterrupt:
        log("\nShutting down...")
        if not args.dry_run:
            pos_dir, _ = get_current_position(trade_symbol)
            if pos_dir != 0:
                log("Closing open position...")
                close_position(trade_symbol)
        log(f"Session: {total_trades} trades")
    except Exception as e:
        log(f"FATAL ERROR: {e}")
        import traceback
        log(traceback.format_exc())
    finally:
        mt5.shutdown()
        log("MT5 disconnected.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ML Scalper MT5 Bot v6")
    parser.add_argument("--lot", type=float, default=0.1)
    parser.add_argument("--model", default="best_eurusd_ml_v6.dill")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--tp", type=int, default=0)
    parser.add_argument("--sl", type=int, default=0)

    args = parser.parse_args()
    run_bot(args)
