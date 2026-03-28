"""Backtest Integrated Execution System (IES/JOAT) on EURUSD 1min
Multi-layer: Regime + Bias + Momentum + Structure + Pressure + Squeeze
"""
import MetaTrader5 as mt5
import pandas as pd
import numpy as np
from datetime import datetime, timezone

mt5.initialize()
rates = mt5.copy_rates_range('EURUSD', mt5.TIMEFRAME_M1, datetime(2026,2,25, tzinfo=timezone.utc), datetime(2026,3,19,23,59, tzinfo=timezone.utc))
mt5.shutdown()

df = pd.DataFrame(rates)
df['time'] = pd.to_datetime(df['time'], unit='s', utc=True)
df = df.set_index('time')
df = df.rename(columns={'open':'Open','high':'High','low':'Low','close':'Close','tick_volume':'Volume'})
df = df[['Open','High','Low','Close','Volume']]
print(f'Bars: {len(df)}, {df.index[0]} to {df.index[-1]}')

SPREAD = 0.00015

def ema(arr, period):
    out = np.full(len(arr), np.nan)
    alpha = 2.0 / (period + 1)
    out[period - 1] = np.mean(arr[:period])
    for i in range(period, len(arr)):
        out[i] = alpha * arr[i] + (1 - alpha) * out[i - 1]
    return out

def sma(arr, period):
    out = np.full(len(arr), np.nan)
    for i in range(period - 1, len(arr)):
        out[i] = np.mean(arr[i - period + 1:i + 1])
    return out

def rma(arr, period):
    """Wilder's smoothing (same as Pine's ta.rma)"""
    out = np.full(len(arr), np.nan)
    out[period] = np.mean(arr[1:period + 1])
    for i in range(period + 1, len(arr)):
        out[i] = (out[i - 1] * (period - 1) + arr[i]) / period
    return out

def calc_rsi(closes, period):
    rsi = np.full(len(closes), np.nan)
    deltas = np.diff(closes)
    gains = np.where(deltas > 0, deltas, 0.0)
    losses = np.where(deltas < 0, -deltas, 0.0)
    avg_gain = np.mean(gains[:period])
    avg_loss = np.mean(losses[:period])
    for i in range(period, len(deltas)):
        avg_gain = (avg_gain * (period - 1) + gains[i]) / period
        avg_loss = (avg_loss * (period - 1) + losses[i]) / period
        if avg_loss == 0:
            rsi[i + 1] = 100
        else:
            rsi[i + 1] = 100 - 100 / (1 + avg_gain / avg_loss)
    return rsi

def calc_adx(highs, lows, closes, period=14):
    n = len(closes)
    tr = np.zeros(n)
    plus_dm = np.zeros(n)
    minus_dm = np.zeros(n)
    for i in range(1, n):
        tr[i] = max(highs[i] - lows[i], abs(highs[i] - closes[i-1]), abs(lows[i] - closes[i-1]))
        pdm = highs[i] - highs[i-1]
        mdm = lows[i-1] - lows[i]
        if pdm > mdm and pdm > 0:
            plus_dm[i] = pdm
        if mdm > pdm and mdm > 0:
            minus_dm[i] = mdm

    smooth_tr = rma(tr, period)
    smooth_plus = rma(plus_dm, period)
    smooth_minus = rma(minus_dm, period)

    plus_di = np.where(smooth_tr > 0, 100 * smooth_plus / smooth_tr, 0)
    minus_di = np.where(smooth_tr > 0, 100 * smooth_minus / smooth_tr, 0)
    di_sum = plus_di + minus_di
    dx = np.where(di_sum > 0, 100 * np.abs(plus_di - minus_di) / di_sum, 0)
    adx = rma(dx, period)
    return adx, plus_di, minus_di

def calc_atr(highs, lows, closes, period):
    n = len(closes)
    tr = np.zeros(n)
    tr[0] = highs[0] - lows[0]
    for i in range(1, n):
        tr[i] = max(highs[i] - lows[i], abs(highs[i] - closes[i-1]), abs(lows[i] - closes[i-1]))
    return rma(tr, period)

def backtest_ies(df, adx_len=14, adx_trend=25, atr_len=14, vol_exp=1.4, vol_con=0.6,
                 ma_fast_p=21, ma_slow_p=55, ma_trend_p=200, bias_thresh=30,
                 rsi_len=14, rsi_bull=55, rsi_bear=45,
                 macd_fast=12, macd_slow=26, macd_sig=9,
                 swing_left=10, swing_right=5,
                 atr_stop_mult=2.0, rr_target1=1.5, rr_target2=2.5,
                 trail_start=1.0, trail_offset=0.5,
                 min_qual=5, cooldown=1,
                 bb_len=20, bb_mult=2.0, kc_len=20, kc_mult=1.5,
                 pressure_len=14, pressure_smooth=5, pressure_mom=10,
                 pressure_high=0.7, pressure_low=0.3, pressure_thresh=0.05,
                 lot=0.5):

    closes = df['Close'].values
    highs = df['High'].values
    lows = df['Low'].values
    volumes = df['Volume'].values
    n = len(closes)

    # Pre-calculate all indicators
    adx, plus_di, minus_di = calc_adx(highs, lows, closes, adx_len)
    atr = calc_atr(highs, lows, closes, atr_len)
    atr_ma = sma(atr, atr_len * 3)

    ma_fast_arr = ema(closes, ma_fast_p)
    ma_slow_arr = ema(closes, ma_slow_p)
    ma_trend_arr = ema(closes, ma_trend_p)

    rsi = calc_rsi(closes, rsi_len)
    macd_line = ema(closes, macd_fast) - ema(closes, macd_slow)
    # Handle NaN in macd_line for ema calculation
    macd_signal_arr = np.full(n, np.nan)
    valid_macd = ~np.isnan(macd_line)
    if np.any(valid_macd):
        first_valid = np.argmax(valid_macd)
        if first_valid + macd_sig < n:
            macd_signal_arr[first_valid + macd_sig - 1] = np.nanmean(macd_line[first_valid:first_valid + macd_sig])
            alpha_m = 2.0 / (macd_sig + 1)
            for i in range(first_valid + macd_sig, n):
                if not np.isnan(macd_line[i]) and not np.isnan(macd_signal_arr[i-1]):
                    macd_signal_arr[i] = alpha_m * macd_line[i] + (1 - alpha_m) * macd_signal_arr[i-1]
    macd_hist = macd_line - macd_signal_arr

    # BB and KC for squeeze
    bb_basis = sma(closes, bb_len)
    bb_std = np.full(n, np.nan)
    for i in range(bb_len - 1, n):
        bb_std[i] = np.std(closes[i - bb_len + 1:i + 1])
    bb_upper = bb_basis + bb_mult * bb_std
    bb_lower = bb_basis - bb_mult * bb_std

    kc_basis = ema(closes, kc_len)
    kc_range = calc_atr(highs, lows, closes, kc_len)
    kc_upper = kc_basis + kc_mult * kc_range
    kc_lower = kc_basis - kc_mult * kc_range

    # Pressure
    range_val = highs - lows
    raw_buy = np.where(range_val > 0, (closes - lows) / range_val, 0.5)
    pressure_ratio = ema(raw_buy, pressure_len)
    pressure_sm = ema(np.nan_to_num(pressure_ratio, nan=0.5), pressure_smooth)

    # Volume MA
    vol_ma = sma(volumes.astype(float), 20)

    # Swing detection
    last_swing_high = np.nan
    last_swing_low = np.nan

    trades = []
    in_trade = False
    daily_pnl = {}
    bars_since_trade = 999
    daily_trades = {}
    entry_price = 0
    entry_bar = 0
    direction = ''
    initial_stop = 0
    trailing_stop = 0
    trade_risk = 0

    start_bar = max(ma_trend_p + 10, atr_len * 3 + 10, bb_len + 10, 200 + 10)

    for i in range(start_bar, n):
        date_key = str(df.index[i].date())
        if date_key not in daily_pnl:
            daily_pnl[date_key] = 0.0
        if date_key not in daily_trades:
            daily_trades[date_key] = 0

        if daily_pnl[date_key] <= -400:
            if in_trade:
                pnl_exit = closes[i]
                pnl = (pnl_exit - entry_price) * (1 if direction == 'BUY' else -1) * lot * 100000
                trades.append({'dir': direction, 'pnl': pnl, 'bars': i - entry_bar, 'date': date_key})
                daily_pnl[date_key] += pnl
                in_trade = False
            continue

        bars_since_trade += 1

        # Skip if indicators not ready
        if np.isnan(adx[i]) or np.isnan(atr[i]) or np.isnan(atr_ma[i]) or np.isnan(ma_fast_arr[i]) or np.isnan(ma_slow_arr[i]) or np.isnan(ma_trend_arr[i]):
            continue
        if np.isnan(rsi[i]) or np.isnan(macd_hist[i]):
            continue

        price = closes[i]

        # --- REGIME ---
        vol_ratio = atr[i] / atr_ma[i] if atr_ma[i] > 0 else 1.0
        regime = 0
        if vol_ratio >= vol_exp and adx[i] < adx_trend:
            regime = 3  # volatile
        elif adx[i] >= adx_trend:
            regime = 1  # trending
        elif vol_ratio <= vol_con:
            regime = 2  # ranging

        regime_allows = regime != 3
        trending = regime == 1

        # --- BIAS ---
        ma_f = ma_fast_arr[i]
        ma_s = ma_slow_arr[i]
        ma_t = ma_trend_arr[i]

        ma_bullish = ma_f > ma_s and ma_s > ma_t
        ma_bearish = ma_f < ma_s and ma_s < ma_t
        price_above = price > ma_f and price > ma_s
        price_below = price < ma_f and price < ma_s

        bias_bull = 0
        if ma_bullish: bias_bull += 30
        if price_above: bias_bull += 20
        if price > ma_t: bias_bull += 20
        if plus_di[i] > minus_di[i]: bias_bull += 30

        bias_bear = 0
        if ma_bearish: bias_bear += 30
        if price_below: bias_bear += 20
        if price < ma_t: bias_bear += 20
        if minus_di[i] > plus_di[i]: bias_bear += 30

        bullish_bias = bias_bull >= bias_thresh
        bearish_bias = bias_bear >= bias_thresh

        # --- MOMENTUM ---
        rsi_bullish = rsi[i] > rsi_bull
        rsi_bearish = rsi[i] < rsi_bear
        rsi_mom_up = rsi[i] > rsi[i-3] if i >= 3 and not np.isnan(rsi[i-3]) else False
        rsi_mom_down = rsi[i] < rsi[i-3] if i >= 3 and not np.isnan(rsi[i-3]) else False

        macd_bull = macd_hist[i] > 0 and macd_hist[i] > macd_hist[i-1] if not np.isnan(macd_hist[i-1]) else False
        macd_bear = macd_hist[i] < 0 and macd_hist[i] < macd_hist[i-1] if not np.isnan(macd_hist[i-1]) else False

        mom_bull = int(rsi_bullish) + int(rsi_mom_up) + int(macd_bull)
        mom_bear = int(rsi_bearish) + int(rsi_mom_down) + int(macd_bear)

        # --- PRESSURE ---
        p_sm = pressure_sm[i] if not np.isnan(pressure_sm[i]) else 0.5
        p_sm_prev = pressure_sm[i - pressure_mom] if i >= pressure_mom and not np.isnan(pressure_sm[i - pressure_mom]) else 0.5
        p_momentum = p_sm - p_sm_prev

        pressure_bull = p_sm > 0.5 + pressure_thresh or p_momentum > pressure_thresh
        pressure_bear = p_sm < 0.5 - pressure_thresh or p_momentum < -pressure_thresh

        # --- SQUEEZE ---
        squeeze_on_now = False
        squeeze_on_prev = False
        if not np.isnan(bb_lower[i]) and not np.isnan(kc_lower[i]):
            squeeze_on_now = bb_lower[i] > kc_lower[i] and bb_upper[i] < kc_upper[i]
        if not np.isnan(bb_lower[i-1]) and not np.isnan(kc_lower[i-1]):
            squeeze_on_prev = bb_lower[i-1] > kc_lower[i-1] and bb_upper[i-1] < kc_upper[i-1]
        squeeze_release = squeeze_on_prev and not squeeze_on_now

        # --- SWING STRUCTURE ---
        if i >= swing_left + swing_right:
            pivot_idx = i - swing_right
            is_swing_high = True
            is_swing_low = True
            for j in range(pivot_idx - swing_left, pivot_idx + swing_right + 1):
                if j == pivot_idx or j < 0 or j >= n:
                    continue
                if highs[j] >= highs[pivot_idx]:
                    is_swing_high = False
                if lows[j] <= lows[pivot_idx]:
                    is_swing_low = False
            if is_swing_high:
                last_swing_high = highs[pivot_idx]
            if is_swing_low:
                last_swing_low = lows[pivot_idx]

        above_swing_low = price > last_swing_low if not np.isnan(last_swing_low) else True
        below_swing_high = price < last_swing_high if not np.isnan(last_swing_high) else True

        # Sweeps
        sweep_low = not np.isnan(last_swing_low) and lows[i] < last_swing_low and price > last_swing_low
        sweep_high = not np.isnan(last_swing_high) and highs[i] > last_swing_high and price < last_swing_high

        struct_bull = int(above_swing_low) + int(price > ma_f)
        struct_bear = int(below_swing_high) + int(price < ma_f)

        # --- VOLUME ---
        vol_ok = True
        if not np.isnan(vol_ma[i]):
            vol_ok = volumes[i] >= vol_ma[i]

        # --- COMPOSITE SCORE ---
        bull_total = (3 if bullish_bias else 0) + mom_bull + struct_bull + (2 if trending else 0) + \
                     int(pressure_bull) + int(sweep_low) + int(squeeze_release)
        bear_total = (3 if bearish_bias else 0) + mom_bear + struct_bear + (2 if trending else 0) + \
                     int(pressure_bear) + int(sweep_high) + int(squeeze_release)

        bull_qualified = bull_total >= min_qual
        bear_qualified = bear_total >= min_qual

        # --- TRIGGERS ---
        cross_ma_long = price > ma_f and closes[i-1] <= ma_fast_arr[i-1] if not np.isnan(ma_fast_arr[i-1]) else False
        cross_macd_long = macd_hist[i] > 0 and macd_hist[i-1] <= 0 if not np.isnan(macd_hist[i-1]) else False
        mom_trigger_long = rsi_mom_up and rsi[i] > 50
        squeeze_trigger_long = squeeze_release and pressure_bull

        cross_ma_short = price < ma_f and closes[i-1] >= ma_fast_arr[i-1] if not np.isnan(ma_fast_arr[i-1]) else False
        cross_macd_short = macd_hist[i] < 0 and macd_hist[i-1] >= 0 if not np.isnan(macd_hist[i-1]) else False
        mom_trigger_short = rsi_mom_down and rsi[i] < 50
        squeeze_trigger_short = squeeze_release and pressure_bear

        bull_trigger = cross_ma_long or cross_macd_long or mom_trigger_long or squeeze_trigger_long or sweep_low
        bear_trigger = cross_ma_short or cross_macd_short or mom_trigger_short or squeeze_trigger_short or sweep_high

        within_limit = daily_trades[date_key] < 30

        long_entry = bull_qualified and bull_trigger and regime_allows and struct_bull >= 1 and vol_ok and bars_since_trade >= cooldown and within_limit
        short_entry = bear_qualified and bear_trigger and regime_allows and struct_bear >= 1 and vol_ok and bars_since_trade >= cooldown and within_limit

        # --- MANAGE TRADE ---
        if in_trade:
            if direction == 'BUY':
                # Trailing stop update
                profit = price - entry_price
                if profit >= trade_risk * trail_start:
                    new_trail = price - trade_risk * trail_offset
                    if new_trail > trailing_stop:
                        trailing_stop = new_trail

                # Check stop
                if lows[i] <= trailing_stop:
                    pnl = (trailing_stop - entry_price - SPREAD) * lot * 100000
                    trades.append({'dir': 'BUY', 'pnl': pnl, 'bars': i - entry_bar, 'date': date_key})
                    daily_pnl[date_key] += pnl
                    in_trade = False
                    bars_since_trade = 0
                # Check TP2
                elif highs[i] >= entry_price + trade_risk * rr_target2:
                    pnl = (trade_risk * rr_target2 - SPREAD) * lot * 100000
                    trades.append({'dir': 'BUY', 'pnl': pnl, 'bars': i - entry_bar, 'date': date_key})
                    daily_pnl[date_key] += pnl
                    in_trade = False
                    bars_since_trade = 0
                # Flip on short signal
                elif short_entry:
                    pnl = (price - entry_price - SPREAD) * lot * 100000
                    trades.append({'dir': 'BUY', 'pnl': pnl, 'bars': i - entry_bar, 'date': date_key})
                    daily_pnl[date_key] += pnl
                    in_trade = False
                    bars_since_trade = 0
                    # Enter short
                    entry_price = price - SPREAD
                    entry_bar = i
                    direction = 'SELL'
                    trade_risk = (last_swing_high if not np.isnan(last_swing_high) else price + atr[i] * atr_stop_mult) - price
                    trade_risk = max(trade_risk, atr[i] * atr_stop_mult)
                    trailing_stop = price + trade_risk
                    in_trade = True
                    daily_trades[date_key] += 1

            elif direction == 'SELL':
                profit = entry_price - price
                if profit >= trade_risk * trail_start:
                    new_trail = price + trade_risk * trail_offset
                    if new_trail < trailing_stop:
                        trailing_stop = new_trail

                if highs[i] >= trailing_stop:
                    pnl = (entry_price - trailing_stop - SPREAD) * lot * 100000
                    trades.append({'dir': 'SELL', 'pnl': pnl, 'bars': i - entry_bar, 'date': date_key})
                    daily_pnl[date_key] += pnl
                    in_trade = False
                    bars_since_trade = 0
                elif lows[i] <= entry_price - trade_risk * rr_target2:
                    pnl = (trade_risk * rr_target2 - SPREAD) * lot * 100000
                    trades.append({'dir': 'SELL', 'pnl': pnl, 'bars': i - entry_bar, 'date': date_key})
                    daily_pnl[date_key] += pnl
                    in_trade = False
                    bars_since_trade = 0
                elif long_entry:
                    pnl = (entry_price - price - SPREAD) * lot * 100000
                    trades.append({'dir': 'SELL', 'pnl': pnl, 'bars': i - entry_bar, 'date': date_key})
                    daily_pnl[date_key] += pnl
                    in_trade = False
                    bars_since_trade = 0
                    entry_price = price + SPREAD
                    entry_bar = i
                    direction = 'BUY'
                    trade_risk = price - (last_swing_low if not np.isnan(last_swing_low) else price - atr[i] * atr_stop_mult)
                    trade_risk = max(trade_risk, atr[i] * atr_stop_mult)
                    trailing_stop = price - trade_risk
                    in_trade = True
                    daily_trades[date_key] += 1

        else:
            if long_entry:
                entry_price = price + SPREAD
                entry_bar = i
                direction = 'BUY'
                trade_risk = price - (last_swing_low if not np.isnan(last_swing_low) else price - atr[i] * atr_stop_mult)
                trade_risk = max(trade_risk, atr[i] * atr_stop_mult)
                trailing_stop = price - trade_risk
                in_trade = True
                bars_since_trade = 0
                daily_trades[date_key] += 1
            elif short_entry:
                entry_price = price - SPREAD
                entry_bar = i
                direction = 'SELL'
                trade_risk = (last_swing_high if not np.isnan(last_swing_high) else price + atr[i] * atr_stop_mult) - price
                trade_risk = max(trade_risk, atr[i] * atr_stop_mult)
                trailing_stop = price + trade_risk
                in_trade = True
                bars_since_trade = 0
                daily_trades[date_key] += 1

    return trades, daily_pnl

# Test a few key parameter combos
results = []
configs = [
    # Default
    {'min_qual': 5, 'atr_stop_mult': 2.0, 'rr_target2': 2.5, 'trail_start': 1.0, 'trail_offset': 0.5, 'lot': 0.5},
    {'min_qual': 5, 'atr_stop_mult': 2.0, 'rr_target2': 2.5, 'trail_start': 1.0, 'trail_offset': 0.5, 'lot': 1.0},
    # Tighter stops
    {'min_qual': 5, 'atr_stop_mult': 1.5, 'rr_target2': 2.0, 'trail_start': 0.8, 'trail_offset': 0.3, 'lot': 0.5},
    {'min_qual': 5, 'atr_stop_mult': 1.5, 'rr_target2': 2.0, 'trail_start': 0.8, 'trail_offset': 0.3, 'lot': 1.0},
    # Wider stops
    {'min_qual': 5, 'atr_stop_mult': 3.0, 'rr_target2': 3.0, 'trail_start': 1.5, 'trail_offset': 0.8, 'lot': 0.5},
    # Higher qual threshold
    {'min_qual': 7, 'atr_stop_mult': 2.0, 'rr_target2': 2.5, 'trail_start': 1.0, 'trail_offset': 0.5, 'lot': 0.5},
    {'min_qual': 7, 'atr_stop_mult': 2.0, 'rr_target2': 2.5, 'trail_start': 1.0, 'trail_offset': 0.5, 'lot': 1.0},
    {'min_qual': 8, 'atr_stop_mult': 2.0, 'rr_target2': 2.5, 'trail_start': 1.0, 'trail_offset': 0.5, 'lot': 0.5},
    # Very selective
    {'min_qual': 9, 'atr_stop_mult': 2.0, 'rr_target2': 3.0, 'trail_start': 1.0, 'trail_offset': 0.5, 'lot': 0.5},
    {'min_qual': 9, 'atr_stop_mult': 2.0, 'rr_target2': 3.0, 'trail_start': 1.0, 'trail_offset': 0.5, 'lot': 1.0},
    # Lower qual, more trades
    {'min_qual': 3, 'atr_stop_mult': 2.0, 'rr_target2': 2.5, 'trail_start': 1.0, 'trail_offset': 0.5, 'lot': 0.5},
    {'min_qual': 4, 'atr_stop_mult': 1.5, 'rr_target2': 2.0, 'trail_start': 0.5, 'trail_offset': 0.3, 'lot': 0.5},
]

for cfg in configs:
    print(f'Testing qual={cfg["min_qual"]} stop={cfg["atr_stop_mult"]} rr={cfg["rr_target2"]} lot={cfg["lot"]}')
    trades, daily_pnl = backtest_ies(df, min_qual=cfg['min_qual'], atr_stop_mult=cfg['atr_stop_mult'],
                                      rr_target2=cfg['rr_target2'], trail_start=cfg['trail_start'],
                                      trail_offset=cfg['trail_offset'], lot=cfg['lot'])
    if len(trades) < 5:
        print(f'  Only {len(trades)} trades, skipping')
        continue
    pnls = [t['pnl'] for t in trades]
    wins = [p for p in pnls if p > 0]
    losses = [p for p in pnls if p <= 0]
    total = sum(pnls)
    wr = len(wins) / len(pnls) * 100
    avg_win = np.mean(wins) if wins else 0
    avg_loss = np.mean(losses) if losses else 0
    worst_day = min(daily_pnl.values()) if daily_pnl else 0
    best_day = max(daily_pnl.values()) if daily_pnl else 0
    results.append({
        'qual': cfg['min_qual'], 'stop': cfg['atr_stop_mult'], 'rr': cfg['rr_target2'],
        'trail': cfg['trail_start'], 'lot': cfg['lot'],
        'trades': len(pnls), 'wr': wr, 'total': total,
        'avg_win': avg_win, 'avg_loss': avg_loss,
        'worst_day': worst_day, 'best_day': best_day
    })
    print(f'  {len(pnls)} trades, WR={wr:.1f}%, Total=${total:.0f}, AvgW=${avg_win:.1f}, AvgL=${avg_loss:.1f}')

results.sort(key=lambda x: x['total'], reverse=True)
print(f'\nAll IES configs ranked (EURUSD 3 weeks):')
print(f'{"Qual":>4} {"Stop":>4} {"RR":>4} {"Trail":>5} {"Lot":>4} {"Trades":>6} {"WR%":>5} {"Total":>8} {"AvgWin":>7} {"AvgLoss":>8} {"WorstDay":>9} {"BestDay":>8}')
for r in results:
    print(f'{r["qual"]:>4} {r["stop"]:>4.1f} {r["rr"]:>4.1f} {r["trail"]:>5.1f} {r["lot"]:>4.1f} {r["trades"]:>6} {r["wr"]:>5.1f} {r["total"]:>8.0f} {r["avg_win"]:>7.1f} {r["avg_loss"]:>8.1f} {r["worst_day"]:>9.0f} {r["best_day"]:>8.0f}')

if results:
    best = results[0]
    print(f'\nBest config daily breakdown:')
    trades, daily_pnl = backtest_ies(df, min_qual=best['qual'], atr_stop_mult=best['stop'],
                                      rr_target2=best['rr'], trail_start=best['trail'], lot=best['lot'])
    for d in sorted(daily_pnl.keys()):
        day_trades = [t for t in trades if t['date'] == d]
        day_wins = len([t for t in day_trades if t['pnl'] > 0])
        print(f'  {d}: ${daily_pnl[d]:>8.0f} ({len(day_trades)} trades, {day_wins} wins)')
