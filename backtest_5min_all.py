"""
EURUSD 5-Minute Strategy Backtest Suite
========================================
Downloads EURUSD M5 data from MT5 (2026-02-25 to 2026-03-19) and tests:
  1. BB Offset (BB20, 2std, offset 10, mean reversion to middle)
  2. RSI Mean Reversion (RSI 2-5, various oversold/overbought)
  3. ATR Trailing Stop (sensitivity 0.5-3, ATR period 5-20, trend following)
  4. IES Multi-Layer (regime + bias + momentum + structure + pressure + squeeze)

Spread: 0.00015 (1.5 pip)
Lot sizes: 0.5 and 1.0
FTMO daily loss limit: $400 protection
$ values at lot * 100000 multiplier
"""

import sys
sys.stdout.reconfigure(line_buffering=True)

import pandas as pd
import numpy as np
import MetaTrader5 as mt5
from datetime import datetime, timezone, timedelta
from itertools import product

# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────
PIP = 0.0001
SPREAD = 0.00015         # 1.5 pips
LOTS = [0.5, 1.0]
FTMO_DAILY_LOSS_LIMIT = 400.0  # $400
MULTIPLIER = 100_000     # lot * 100000

# ─────────────────────────────────────────────────────────────────────────────
# Download data
# ─────────────────────────────────────────────────────────────────────────────
print('=' * 100)
print('EURUSD M5 STRATEGY BACKTEST SUITE')
print('=' * 100)
print(f'Spread: {SPREAD/PIP:.1f} pips ({SPREAD})')
print(f'Lot sizes: {LOTS}')
print(f'FTMO daily loss limit: ${FTMO_DAILY_LOSS_LIMIT}')
print(f'Multiplier: lot * {MULTIPLIER}')
print()

print('Initializing MT5 and downloading EURUSD M5 data...')
if not mt5.initialize():
    print('MT5 initialization failed!')
    sys.exit(1)

start_date = datetime(2026, 2, 25, tzinfo=timezone.utc)
end_date = datetime(2026, 3, 19, 23, 59, tzinfo=timezone.utc)

all_dfs = []
current = start_date
while current < end_date:
    chunk_end = min(current + timedelta(days=10), end_date)
    rates = mt5.copy_rates_range('EURUSD', mt5.TIMEFRAME_M5, current, chunk_end)
    if rates is not None and len(rates) > 0:
        d = pd.DataFrame(rates)
        all_dfs.append(d)
        print(f'  {current.date()} to {chunk_end.date()}: {len(d)} bars')
    current = chunk_end

mt5.shutdown()

if not all_dfs:
    print('No data downloaded!')
    sys.exit(1)

df = pd.concat(all_dfs, ignore_index=True)
df['time'] = pd.to_datetime(df['time'], unit='s', utc=True)
df = df.set_index('time')
df = df.rename(columns={'open': 'Open', 'high': 'High', 'low': 'Low', 'close': 'Close'})
df = df[~df.index.duplicated()].sort_index()
print(f'Total: {len(df)} bars, {df.index[0]} to {df.index[-1]}')
print(f'Trading days: {len(df.index.normalize().unique())}')

close = df['Close'].values
high = df['High'].values
low = df['Low'].values
op = df['Open'].values
n_bars = len(close)
dates = df.index

# Pre-compute date for each bar (for daily loss tracking)
bar_dates = df.index.date


# ─────────────────────────────────────────────────────────────────────────────
# FTMO Daily Loss Protection
# ─────────────────────────────────────────────────────────────────────────────
def apply_ftmo_daily_limit(trades_list, lot):
    """Filter trades enforcing FTMO daily loss limit.
    If cumulative loss for a day hits -$400, skip remaining trades that day."""
    if not trades_list:
        return trades_list
    filtered = []
    daily_pnl = {}
    blocked_days = set()

    for t in trades_list:
        day = t['entry_time'].date()
        if day in blocked_days:
            continue

        dollar_pnl = t['pnl_pips'] * PIP * lot * MULTIPLIER
        current_day_pnl = daily_pnl.get(day, 0.0)

        # Check if this trade would breach the limit
        if current_day_pnl + dollar_pnl < -FTMO_DAILY_LOSS_LIMIT:
            # Take the trade but cap the loss, then block the day
            dollar_pnl = -FTMO_DAILY_LOSS_LIMIT - current_day_pnl
            t_copy = t.copy()
            t_copy['pnl_pips'] = dollar_pnl / (PIP * lot * MULTIPLIER)
            t_copy['ftmo_capped'] = True
            filtered.append(t_copy)
            daily_pnl[day] = current_day_pnl + dollar_pnl
            blocked_days.add(day)
        else:
            t_copy = t.copy()
            t_copy['ftmo_capped'] = False
            filtered.append(t_copy)
            daily_pnl[day] = current_day_pnl + dollar_pnl

            # Check if after this trade we hit the limit
            if daily_pnl[day] <= -FTMO_DAILY_LOSS_LIMIT:
                blocked_days.add(day)

    return filtered


def compute_stats(trades_list, lot, label):
    """Compute stats from list of trade dicts with 'pnl_pips' key."""
    if not trades_list:
        return None

    pnls_pips = np.array([t['pnl_pips'] for t in trades_list])
    dollar_pnls = pnls_pips * PIP * lot * MULTIPLIER
    total_pnl = np.sum(dollar_pnls)
    n_trades = len(trades_list)
    wins = np.sum(dollar_pnls > 0)
    losses = np.sum(dollar_pnls <= 0)
    wr = 100.0 * wins / n_trades if n_trades > 0 else 0
    gross_win = np.sum(dollar_pnls[dollar_pnls > 0])
    gross_loss = abs(np.sum(dollar_pnls[dollar_pnls <= 0]))
    pf = gross_win / gross_loss if gross_loss > 0.01 else 99.0
    cumsum = np.cumsum(dollar_pnls)
    peak = np.maximum.accumulate(cumsum)
    max_dd = np.max(peak - cumsum)
    avg_win = np.mean(dollar_pnls[dollar_pnls > 0]) if wins > 0 else 0
    avg_loss = np.mean(dollar_pnls[dollar_pnls <= 0]) if losses > 0 else 0

    days_traded = len(set(t['entry_time'].date() for t in trades_list))
    total_days = (dates[-1] - dates[0]).days
    tpd = n_trades / max(total_days, 1)

    return {
        'label': label,
        'lot': lot,
        'trades': n_trades,
        'wins': int(wins),
        'wr': round(wr, 1),
        'total_pnl': round(total_pnl, 2),
        'pf': round(pf, 2),
        'max_dd': round(max_dd, 2),
        'avg_win': round(avg_win, 2),
        'avg_loss': round(avg_loss, 2),
        'tpd': round(tpd, 1),
        'days_traded': days_traded,
        'trades_list': trades_list,
        'dollar_pnls': dollar_pnls,
    }


def print_daily_breakdown(stats):
    """Print daily PnL breakdown for a result."""
    if stats is None:
        return
    trades = stats['trades_list']
    lot = stats['lot']
    daily = {}
    for t in trades:
        day = t['entry_time'].date()
        dpnl = t['pnl_pips'] * PIP * lot * MULTIPLIER
        if day not in daily:
            daily[day] = {'pnl': 0, 'trades': 0, 'wins': 0}
        daily[day]['pnl'] += dpnl
        daily[day]['trades'] += 1
        if dpnl > 0:
            daily[day]['wins'] += 1

    print(f'\n  Daily breakdown for: {stats["label"]} (lot={lot}):')
    print(f'  {"Date":>12s}  {"Trades":>6s}  {"Wins":>5s}  {"WR%":>6s}  {"PnL($)":>10s}  {"CumPnL($)":>10s}')
    cum = 0
    for day in sorted(daily.keys()):
        d = daily[day]
        cum += d['pnl']
        wr = 100 * d['wins'] / d['trades'] if d['trades'] > 0 else 0
        marker = ' *** FTMO RISK' if d['pnl'] <= -FTMO_DAILY_LOSS_LIMIT * 0.8 else ''
        print(f'  {str(day):>12s}  {d["trades"]:>6d}  {d["wins"]:>5d}  {wr:>5.1f}%  ${d["pnl"]:>9.2f}  ${cum:>9.2f}{marker}')
    print(f'  {"TOTAL":>12s}  {stats["trades"]:>6d}  {stats["wins"]:>5d}  {stats["wr"]:>5.1f}%  ${stats["total_pnl"]:>9.2f}')


# ─────────────────────────────────────────────────────────────────────────────
# Pre-compute common indicators
# ─────────────────────────────────────────────────────────────────────────────
print('\nPre-computing indicators...')

# Bollinger Bands (20, 2std)
sma20 = pd.Series(close).rolling(20).mean().values
std20 = pd.Series(close).rolling(20).std().values
upper_bb20 = sma20 + 2 * std20
lower_bb20 = sma20 - 2 * std20
middle_bb20 = sma20

# EMAs
ema10 = pd.Series(close).ewm(span=10).mean().values
ema20 = pd.Series(close).ewm(span=20).mean().values
ema50 = pd.Series(close).ewm(span=50).mean().values

# RSI for various periods
def compute_rsi(series, period):
    delta = np.diff(series, prepend=series[0])
    gain = np.where(delta > 0, delta, 0.0)
    loss = np.where(delta < 0, -delta, 0.0)
    ag = pd.Series(gain).rolling(period).mean().values
    al = pd.Series(loss).rolling(period).mean().values
    rs = ag / np.where(al > 0, al, 1e-10)
    return 100 - 100 / (1 + rs)

rsi_2 = compute_rsi(close, 2)
rsi_3 = compute_rsi(close, 3)
rsi_4 = compute_rsi(close, 4)
rsi_5 = compute_rsi(close, 5)
rsi_14 = compute_rsi(close, 14)
rsi_map = {2: rsi_2, 3: rsi_3, 4: rsi_4, 5: rsi_5}

# ATR
def compute_atr(period):
    tr = np.maximum(high - low, np.maximum(abs(high - np.roll(close, 1)), abs(low - np.roll(close, 1))))
    tr[0] = high[0] - low[0]
    return pd.Series(tr).rolling(period).mean().values

atr_map = {}
for p in [5, 7, 10, 14, 20]:
    atr_map[p] = compute_atr(p)

# ADX (14-period) for regime detection
def compute_adx(period=14):
    plus_dm = np.zeros(n_bars)
    minus_dm = np.zeros(n_bars)
    tr_arr = np.zeros(n_bars)
    for i in range(1, n_bars):
        up = high[i] - high[i-1]
        down = low[i-1] - low[i]
        plus_dm[i] = up if (up > down and up > 0) else 0
        minus_dm[i] = down if (down > up and down > 0) else 0
        tr_arr[i] = max(high[i] - low[i], abs(high[i] - close[i-1]), abs(low[i] - close[i-1]))
    tr_arr[0] = high[0] - low[0]

    atr_s = pd.Series(tr_arr).rolling(period).mean().values
    plus_di = 100 * pd.Series(plus_dm).rolling(period).mean().values / np.where(atr_s > 0, atr_s, 1e-10)
    minus_di = 100 * pd.Series(minus_dm).rolling(period).mean().values / np.where(atr_s > 0, atr_s, 1e-10)
    dx = 100 * np.abs(plus_di - minus_di) / np.where((plus_di + minus_di) > 0, plus_di + minus_di, 1e-10)
    adx_val = pd.Series(dx).rolling(period).mean().values
    return adx_val, plus_di, minus_di

adx, plus_di, minus_di = compute_adx(14)

# Volume proxy (tick_volume from MT5 data)
if 'tick_volume' in df.columns:
    volume = df['tick_volume'].values.astype(float)
else:
    volume = np.ones(n_bars)

# Keltner Channel for squeeze detection
kc_mid = ema20.copy()
atr_20 = atr_map[20] if 20 in atr_map else compute_atr(20)
kc_upper = kc_mid + 1.5 * atr_20
kc_lower = kc_mid - 1.5 * atr_20

# Squeeze: BB inside KC
squeeze = (lower_bb20 > kc_lower) & (upper_bb20 < kc_upper)

print('  Indicators computed.')

all_results = []

# =============================================================================
# STRATEGY 1: BB OFFSET (BB20, 2std, offset 10, mean reversion to middle)
# =============================================================================
print('\n' + '=' * 100)
print('STRATEGY 1: BB OFFSET — Mean Reversion to Middle Band')
print('=' * 100)

for offset in [5, 10, 15]:
    # Offset BB: compare price to BB from N bars ago
    offset_upper = np.full(n_bars, np.nan)
    offset_lower = np.full(n_bars, np.nan)
    if offset < n_bars:
        offset_upper[offset:] = upper_bb20[:-offset]
        offset_lower[offset:] = lower_bb20[:-offset]

    for sl_pips in [10, 15, 20, 30]:
        for ema_filter in [None, 'ema20', 'ema50']:
            for directions in [['BUY', 'SELL'], ['BUY'], ['SELL']]:
                for min_pen_pips in [1, 2, 3, 5]:
                    trades = []
                    in_trade = False
                    entry_price = 0
                    direction = None
                    entry_bar = 0
                    entry_time = None
                    max_hold = 60  # 60 bars = 5 hours

                    for i in range(max(offset + 20, 50), n_bars):
                        if np.isnan(offset_upper[i]) or np.isnan(offset_lower[i]) or np.isnan(middle_bb20[i]):
                            continue

                        if in_trade:
                            bars_held = i - entry_bar
                            pnl_raw = 0
                            exit_reason = None

                            if direction == 'BUY':
                                unrealised = close[i] - entry_price
                                sl_val = sl_pips * PIP
                                if unrealised <= -sl_val:
                                    pnl_raw = -sl_pips
                                    exit_reason = 'SL'
                                elif close[i] >= middle_bb20[i]:
                                    pnl_raw = (close[i] - entry_price) / PIP
                                    exit_reason = 'MID_BB'
                                elif bars_held >= max_hold:
                                    pnl_raw = (close[i] - entry_price) / PIP
                                    exit_reason = 'TIME'
                            else:
                                unrealised = entry_price - close[i]
                                sl_val = sl_pips * PIP
                                if unrealised <= -sl_val:
                                    pnl_raw = -sl_pips
                                    exit_reason = 'SL'
                                elif close[i] <= middle_bb20[i]:
                                    pnl_raw = (entry_price - close[i]) / PIP
                                    exit_reason = 'MID_BB'
                                elif bars_held >= max_hold:
                                    pnl_raw = (entry_price - close[i]) / PIP
                                    exit_reason = 'TIME'

                            if exit_reason:
                                pnl_with_spread = pnl_raw - (SPREAD / PIP)  # Subtract spread in pips
                                trades.append({
                                    'entry_time': entry_time,
                                    'exit_time': dates[i],
                                    'direction': direction,
                                    'pnl_pips': pnl_with_spread,
                                    'bars': bars_held,
                                    'reason': exit_reason,
                                })
                                in_trade = False

                        else:
                            # EMA filter
                            if ema_filter == 'ema20':
                                if 'BUY' in directions and close[i] > ema20[i]:
                                    continue  # Only buy below EMA
                                if 'SELL' in directions and close[i] < ema20[i]:
                                    continue  # Only sell above EMA
                            elif ema_filter == 'ema50':
                                if 'BUY' in directions and close[i] > ema50[i]:
                                    continue
                                if 'SELL' in directions and close[i] < ema50[i]:
                                    continue

                            min_pen = min_pen_pips * PIP

                            if 'BUY' in directions and close[i] < offset_lower[i] and (offset_lower[i] - close[i]) >= min_pen:
                                in_trade = True
                                direction = 'BUY'
                                entry_price = close[i] + SPREAD / 2
                                entry_bar = i
                                entry_time = dates[i]
                            elif 'SELL' in directions and close[i] > offset_upper[i] and (close[i] - offset_upper[i]) >= min_pen:
                                in_trade = True
                                direction = 'SELL'
                                entry_price = close[i] - SPREAD / 2
                                entry_bar = i
                                entry_time = dates[i]

                    if len(trades) >= 3:
                        dir_label = '+'.join(directions)
                        ema_label = ema_filter if ema_filter else 'noEMA'
                        label = f'BB_OFF{offset}_SL{sl_pips}_{ema_label}_{dir_label}_pen{min_pen_pips}'
                        for lot in LOTS:
                            ftmo_trades = apply_ftmo_daily_limit(trades, lot)
                            stats = compute_stats(ftmo_trades, lot, label)
                            if stats:
                                all_results.append(stats)

print(f'  BB Offset combos tested. Running total results: {len(all_results)}')


# =============================================================================
# STRATEGY 2: RSI MEAN REVERSION
# =============================================================================
print('\n' + '=' * 100)
print('STRATEGY 2: RSI MEAN REVERSION')
print('=' * 100)

for rsi_period in [2, 3, 4, 5]:
    rsi = rsi_map[rsi_period]
    for oversold, overbought in [(5, 95), (10, 90), (15, 85), (20, 80), (25, 75), (30, 70)]:
        for sl_pips in [10, 15, 20, 30]:
            for tp_mode in ['opposite_signal', 'fixed_tp']:
                for tp_pips in ([15, 20, 30] if tp_mode == 'fixed_tp' else [0]):
                    trades = []
                    in_trade = False
                    entry_price = 0
                    direction = None
                    entry_bar = 0
                    entry_time = None
                    max_hold = 48  # 48 bars = 4 hours

                    for i in range(max(rsi_period + 5, 20), n_bars):
                        if np.isnan(rsi[i]):
                            continue

                        if in_trade:
                            bars_held = i - entry_bar
                            pnl_raw = 0
                            exit_reason = None
                            sl_val = sl_pips * PIP

                            if direction == 'BUY':
                                unrealised = close[i] - entry_price
                                if unrealised <= -sl_val:
                                    pnl_raw = -sl_pips
                                    exit_reason = 'SL'
                                elif tp_mode == 'opposite_signal' and rsi[i] > overbought:
                                    pnl_raw = (close[i] - entry_price) / PIP
                                    exit_reason = 'RSI_OB'
                                elif tp_mode == 'fixed_tp' and (close[i] - entry_price) >= tp_pips * PIP:
                                    pnl_raw = tp_pips
                                    exit_reason = 'TP'
                                elif bars_held >= max_hold:
                                    pnl_raw = (close[i] - entry_price) / PIP
                                    exit_reason = 'TIME'
                            else:
                                unrealised = entry_price - close[i]
                                if unrealised <= -sl_val:
                                    pnl_raw = -sl_pips
                                    exit_reason = 'SL'
                                elif tp_mode == 'opposite_signal' and rsi[i] < oversold:
                                    pnl_raw = (entry_price - close[i]) / PIP
                                    exit_reason = 'RSI_OS'
                                elif tp_mode == 'fixed_tp' and (entry_price - close[i]) >= tp_pips * PIP:
                                    pnl_raw = tp_pips
                                    exit_reason = 'TP'
                                elif bars_held >= max_hold:
                                    pnl_raw = (entry_price - close[i]) / PIP
                                    exit_reason = 'TIME'

                            if exit_reason:
                                pnl_with_spread = pnl_raw - (SPREAD / PIP)
                                trades.append({
                                    'entry_time': entry_time,
                                    'exit_time': dates[i],
                                    'direction': direction,
                                    'pnl_pips': pnl_with_spread,
                                    'bars': bars_held,
                                    'reason': exit_reason,
                                })
                                in_trade = False
                        else:
                            if rsi[i] < oversold:
                                in_trade = True
                                direction = 'BUY'
                                entry_price = close[i] + SPREAD / 2
                                entry_bar = i
                                entry_time = dates[i]
                            elif rsi[i] > overbought:
                                in_trade = True
                                direction = 'SELL'
                                entry_price = close[i] - SPREAD / 2
                                entry_bar = i
                                entry_time = dates[i]

                    if len(trades) >= 3:
                        tp_label = f'exit_{tp_mode}' if tp_mode == 'opposite_signal' else f'TP{tp_pips}'
                        label = f'RSI{rsi_period}_OS{oversold}_OB{overbought}_SL{sl_pips}_{tp_label}'
                        for lot in LOTS:
                            ftmo_trades = apply_ftmo_daily_limit(trades, lot)
                            stats = compute_stats(ftmo_trades, lot, label)
                            if stats:
                                all_results.append(stats)

print(f'  RSI combos tested. Running total results: {len(all_results)}')


# =============================================================================
# STRATEGY 3: ATR TRAILING STOP (Trend Following)
# =============================================================================
print('\n' + '=' * 100)
print('STRATEGY 3: ATR TRAILING STOP — Trend Following')
print('=' * 100)

for atr_period in [5, 7, 10, 14, 20]:
    atr_vals = atr_map[atr_period]
    for sensitivity in [0.5, 1.0, 1.5, 2.0, 2.5, 3.0]:
        for ema_trend_filter in [None, 'ema20_50']:
            # Compute ATR trailing stop (SuperTrend-like)
            trail_upper = np.zeros(n_bars)
            trail_lower = np.zeros(n_bars)
            trend_dir = np.zeros(n_bars)  # 1=up, -1=down

            for i in range(1, n_bars):
                if np.isnan(atr_vals[i]):
                    trail_upper[i] = close[i] + sensitivity * (high[i] - low[i])
                    trail_lower[i] = close[i] - sensitivity * (high[i] - low[i])
                    trend_dir[i] = trend_dir[i-1]
                    continue

                basic_upper = (high[i] + low[i]) / 2 + sensitivity * atr_vals[i]
                basic_lower = (high[i] + low[i]) / 2 - sensitivity * atr_vals[i]

                # Upper band: can only decrease
                trail_upper[i] = min(basic_upper, trail_upper[i-1]) if close[i-1] <= trail_upper[i-1] else basic_upper
                # Lower band: can only increase
                trail_lower[i] = max(basic_lower, trail_lower[i-1]) if close[i-1] >= trail_lower[i-1] else basic_lower

                # Trend direction
                if close[i] > trail_upper[i-1]:
                    trend_dir[i] = 1
                elif close[i] < trail_lower[i-1]:
                    trend_dir[i] = -1
                else:
                    trend_dir[i] = trend_dir[i-1]

            # Generate trades on trend change
            trades = []
            in_trade = False
            entry_price = 0
            direction = None
            entry_bar = 0
            entry_time = None
            trail_stop = 0

            start_bar = max(atr_period + 5, 25)

            for i in range(start_bar, n_bars):
                if np.isnan(atr_vals[i]):
                    continue

                if in_trade:
                    # Update trailing stop
                    if direction == 'BUY':
                        new_stop = close[i] - sensitivity * atr_vals[i]
                        trail_stop = max(trail_stop, new_stop)
                        if low[i] <= trail_stop:
                            pnl_raw = (trail_stop - entry_price) / PIP
                            pnl_with_spread = pnl_raw - (SPREAD / PIP)
                            trades.append({
                                'entry_time': entry_time,
                                'exit_time': dates[i],
                                'direction': direction,
                                'pnl_pips': pnl_with_spread,
                                'bars': i - entry_bar,
                                'reason': 'TRAIL',
                            })
                            in_trade = False
                        # Reverse on trend change
                        elif trend_dir[i] == -1 and trend_dir[i-1] == 1:
                            pnl_raw = (close[i] - entry_price) / PIP
                            pnl_with_spread = pnl_raw - (SPREAD / PIP)
                            trades.append({
                                'entry_time': entry_time,
                                'exit_time': dates[i],
                                'direction': direction,
                                'pnl_pips': pnl_with_spread,
                                'bars': i - entry_bar,
                                'reason': 'REVERSE',
                            })
                            in_trade = False
                    else:  # SELL
                        new_stop = close[i] + sensitivity * atr_vals[i]
                        trail_stop = min(trail_stop, new_stop)
                        if high[i] >= trail_stop:
                            pnl_raw = (entry_price - trail_stop) / PIP
                            pnl_with_spread = pnl_raw - (SPREAD / PIP)
                            trades.append({
                                'entry_time': entry_time,
                                'exit_time': dates[i],
                                'direction': direction,
                                'pnl_pips': pnl_with_spread,
                                'bars': i - entry_bar,
                                'reason': 'TRAIL',
                            })
                            in_trade = False
                        elif trend_dir[i] == 1 and trend_dir[i-1] == -1:
                            pnl_raw = (entry_price - close[i]) / PIP
                            pnl_with_spread = pnl_raw - (SPREAD / PIP)
                            trades.append({
                                'entry_time': entry_time,
                                'exit_time': dates[i],
                                'direction': direction,
                                'pnl_pips': pnl_with_spread,
                                'bars': i - entry_bar,
                                'reason': 'REVERSE',
                            })
                            in_trade = False

                if not in_trade:
                    # Entry on trend change
                    if trend_dir[i] == 1 and trend_dir[i-1] <= 0:
                        # EMA trend filter
                        if ema_trend_filter == 'ema20_50' and ema20[i] < ema50[i]:
                            continue  # Only buy in uptrend
                        in_trade = True
                        direction = 'BUY'
                        entry_price = close[i] + SPREAD / 2
                        entry_bar = i
                        entry_time = dates[i]
                        trail_stop = close[i] - sensitivity * atr_vals[i]

                    elif trend_dir[i] == -1 and trend_dir[i-1] >= 0:
                        if ema_trend_filter == 'ema20_50' and ema20[i] > ema50[i]:
                            continue  # Only sell in downtrend
                        in_trade = True
                        direction = 'SELL'
                        entry_price = close[i] - SPREAD / 2
                        entry_bar = i
                        entry_time = dates[i]
                        trail_stop = close[i] + sensitivity * atr_vals[i]

            if len(trades) >= 3:
                ema_label = 'EMA_filt' if ema_trend_filter else 'noFilt'
                label = f'ATR{atr_period}_sens{sensitivity}_{ema_label}'
                for lot in LOTS:
                    ftmo_trades = apply_ftmo_daily_limit(trades, lot)
                    stats = compute_stats(ftmo_trades, lot, label)
                    if stats:
                        all_results.append(stats)

print(f'  ATR Trailing combos tested. Running total results: {len(all_results)}')


# =============================================================================
# STRATEGY 4: IES MULTI-LAYER
# (Regime + Bias + Momentum + Structure + Pressure + Squeeze)
# =============================================================================
print('\n' + '=' * 100)
print('STRATEGY 4: IES MULTI-LAYER')
print('  Regime(ADX) + Bias(EMA) + Momentum(RSI) + Structure(S/R) + Pressure(Volume) + Squeeze(BB/KC)')
print('=' * 100)

# Pre-compute structure levels (swing high/low)
swing_high = np.full(n_bars, np.nan)
swing_low = np.full(n_bars, np.nan)
lookback_struct = 10
for i in range(lookback_struct, n_bars - lookback_struct):
    if high[i] == np.max(high[i-lookback_struct:i+lookback_struct+1]):
        swing_high[i] = high[i]
    if low[i] == np.min(low[i-lookback_struct:i+lookback_struct+1]):
        swing_low[i] = low[i]

# Forward-fill swing levels
last_sh = np.nan
last_sl_val = np.nan
nearest_resistance = np.full(n_bars, np.nan)
nearest_support = np.full(n_bars, np.nan)
for i in range(n_bars):
    if not np.isnan(swing_high[i]):
        last_sh = swing_high[i]
    if not np.isnan(swing_low[i]):
        last_sl_val = swing_low[i]
    nearest_resistance[i] = last_sh
    nearest_support[i] = last_sl_val

# Volume pressure: compare current volume to average
vol_avg = pd.Series(volume).rolling(20).mean().values
vol_ratio = volume / np.where(vol_avg > 0, vol_avg, 1)

# Momentum histogram (MACD-like)
ema12 = pd.Series(close).ewm(span=12).mean().values
ema26 = pd.Series(close).ewm(span=26).mean().values
macd_line = ema12 - ema26
signal_line = pd.Series(macd_line).ewm(span=9).mean().values
macd_hist = macd_line - signal_line

for adx_thresh in [15, 20, 25]:
    for rsi_os, rsi_ob in [(25, 75), (30, 70), (35, 65)]:
        for min_layers in [3, 4, 5]:
            for sl_pips in [10, 15, 20]:
                for tp_pips in [15, 20, 30, 40]:
                    trades = []
                    in_trade = False
                    entry_price = 0
                    direction = None
                    entry_bar = 0
                    entry_time = None
                    max_hold = 60

                    for i in range(50, n_bars):
                        if np.isnan(adx[i]) or np.isnan(rsi_14[i]):
                            continue

                        if in_trade:
                            bars_held = i - entry_bar
                            pnl_raw = 0
                            exit_reason = None
                            sl_val = sl_pips * PIP
                            tp_val = tp_pips * PIP

                            if direction == 'BUY':
                                if (close[i] - entry_price) >= tp_val:
                                    pnl_raw = tp_pips
                                    exit_reason = 'TP'
                                elif (entry_price - close[i]) >= sl_val:
                                    pnl_raw = -sl_pips
                                    exit_reason = 'SL'
                                elif bars_held >= max_hold:
                                    pnl_raw = (close[i] - entry_price) / PIP
                                    exit_reason = 'TIME'
                            else:
                                if (entry_price - close[i]) >= tp_val:
                                    pnl_raw = tp_pips
                                    exit_reason = 'TP'
                                elif (close[i] - entry_price) >= sl_val:
                                    pnl_raw = -sl_pips
                                    exit_reason = 'SL'
                                elif bars_held >= max_hold:
                                    pnl_raw = (entry_price - close[i]) / PIP
                                    exit_reason = 'TIME'

                            if exit_reason:
                                pnl_with_spread = pnl_raw - (SPREAD / PIP)
                                trades.append({
                                    'entry_time': entry_time,
                                    'exit_time': dates[i],
                                    'direction': direction,
                                    'pnl_pips': pnl_with_spread,
                                    'bars': bars_held,
                                    'reason': exit_reason,
                                })
                                in_trade = False
                        else:
                            # Count confluence layers
                            buy_layers = 0
                            sell_layers = 0

                            # Layer 1: REGIME — Is market trending? (ADX)
                            trending = adx[i] > adx_thresh
                            mean_reverting = adx[i] < adx_thresh

                            # Layer 2: BIAS — EMA alignment
                            bullish_bias = ema20[i] > ema50[i]
                            bearish_bias = ema20[i] < ema50[i]

                            # Layer 3: MOMENTUM — RSI
                            rsi_bullish = rsi_14[i] < rsi_os  # Oversold = buy opportunity
                            rsi_bearish = rsi_14[i] > rsi_ob  # Overbought = sell opportunity

                            # Layer 4: STRUCTURE — Near support/resistance
                            near_support = not np.isnan(nearest_support[i]) and abs(close[i] - nearest_support[i]) < 10 * PIP
                            near_resistance = not np.isnan(nearest_resistance[i]) and abs(close[i] - nearest_resistance[i]) < 10 * PIP

                            # Layer 5: PRESSURE — Volume above average
                            high_volume = vol_ratio[i] > 1.2

                            # Layer 6: SQUEEZE — BB squeeze releasing
                            squeeze_release_up = False
                            squeeze_release_down = False
                            if i >= 3:
                                was_squeezed = any(squeeze[i-j] for j in range(1, min(4, i+1)))
                                if was_squeezed and not squeeze[i]:
                                    if macd_hist[i] > 0:
                                        squeeze_release_up = True
                                    else:
                                        squeeze_release_down = True

                            # Layer 7: MACD momentum confirmation
                            macd_bull = macd_hist[i] > 0 and macd_hist[i] > macd_hist[i-1]
                            macd_bear = macd_hist[i] < 0 and macd_hist[i] < macd_hist[i-1]

                            # BUY confluence
                            if mean_reverting and rsi_bullish:
                                buy_layers += 1  # Mean reversion buy
                            if trending and bullish_bias:
                                buy_layers += 1  # Trend continuation buy
                            if rsi_bullish:
                                buy_layers += 1
                            if near_support:
                                buy_layers += 1
                            if high_volume and close[i] > op[i]:
                                buy_layers += 1  # Bullish volume
                            if squeeze_release_up:
                                buy_layers += 1
                            if macd_bull:
                                buy_layers += 1

                            # SELL confluence
                            if mean_reverting and rsi_bearish:
                                sell_layers += 1
                            if trending and bearish_bias:
                                sell_layers += 1
                            if rsi_bearish:
                                sell_layers += 1
                            if near_resistance:
                                sell_layers += 1
                            if high_volume and close[i] < op[i]:
                                sell_layers += 1
                            if squeeze_release_down:
                                sell_layers += 1
                            if macd_bear:
                                sell_layers += 1

                            # Entry when enough layers agree
                            if buy_layers >= min_layers and buy_layers > sell_layers:
                                in_trade = True
                                direction = 'BUY'
                                entry_price = close[i] + SPREAD / 2
                                entry_bar = i
                                entry_time = dates[i]
                            elif sell_layers >= min_layers and sell_layers > buy_layers:
                                in_trade = True
                                direction = 'SELL'
                                entry_price = close[i] - SPREAD / 2
                                entry_bar = i
                                entry_time = dates[i]

                    if len(trades) >= 3:
                        label = f'IES_ADX{adx_thresh}_RSI{rsi_os}_{rsi_ob}_layers{min_layers}_SL{sl_pips}_TP{tp_pips}'
                        for lot in LOTS:
                            ftmo_trades = apply_ftmo_daily_limit(trades, lot)
                            stats = compute_stats(ftmo_trades, lot, label)
                            if stats:
                                all_results.append(stats)

print(f'  IES combos tested. Running total results: {len(all_results)}')


# =============================================================================
# RESULTS
# =============================================================================
print('\n' + '=' * 100)
print(f'TOTAL CONFIGURATIONS TESTED: {len(all_results)}')
print('=' * 100)

if not all_results:
    print('\nNO RESULTS GENERATED')
    sys.exit(0)

# Sort by total PnL
all_results.sort(key=lambda x: x['total_pnl'], reverse=True)

print(f'\n{"=" * 120}')
print(f'TOP 15 RESULTS BY TOTAL PnL ($)')
print(f'{"=" * 120}')
print(f'{"#":>3s}  {"Strategy":55s}  {"Lot":>4s}  {"Trades":>6s}  {"WR%":>6s}  {"PF":>6s}  {"TotalPnL($)":>12s}  {"MaxDD($)":>10s}  {"AvgWin($)":>10s}  {"AvgLoss($)":>10s}  {"T/day":>5s}')
print('-' * 145)

for rank, r in enumerate(all_results[:15], 1):
    marker = ' <<<' if r['total_pnl'] > 0 else ''
    print(f'{rank:>3d}  {r["label"]:55s}  {r["lot"]:>4.1f}  {r["trades"]:>6d}  {r["wr"]:>5.1f}%  {r["pf"]:>6.2f}  ${r["total_pnl"]:>10.2f}  ${r["max_dd"]:>9.2f}  ${r["avg_win"]:>9.2f}  ${r["avg_loss"]:>9.2f}  {r["tpd"]:>5.1f}{marker}')


# Print top 15 by profit factor (min 10 trades)
profitable_high_pf = [r for r in all_results if r['total_pnl'] > 0 and r['trades'] >= 10]
profitable_high_pf.sort(key=lambda x: x['pf'], reverse=True)

print(f'\n{"=" * 120}')
print(f'TOP 15 PROFITABLE RESULTS BY PROFIT FACTOR (min 10 trades)')
print(f'{"=" * 120}')
print(f'{"#":>3s}  {"Strategy":55s}  {"Lot":>4s}  {"Trades":>6s}  {"WR%":>6s}  {"PF":>6s}  {"TotalPnL($)":>12s}  {"MaxDD($)":>10s}  {"AvgWin($)":>10s}  {"AvgLoss($)":>10s}  {"T/day":>5s}')
print('-' * 145)

for rank, r in enumerate(profitable_high_pf[:15], 1):
    print(f'{rank:>3d}  {r["label"]:55s}  {r["lot"]:>4.1f}  {r["trades"]:>6d}  {r["wr"]:>5.1f}%  {r["pf"]:>6.2f}  ${r["total_pnl"]:>10.2f}  ${r["max_dd"]:>9.2f}  ${r["avg_win"]:>9.2f}  ${r["avg_loss"]:>9.2f}  {r["tpd"]:>5.1f}')


# Strategy-specific top 5
for strat_prefix, strat_name in [('BB_OFF', 'BB OFFSET'), ('RSI', 'RSI MEAN REVERSION'),
                                   ('ATR', 'ATR TRAILING STOP'), ('IES', 'IES MULTI-LAYER')]:
    strat_results = [r for r in all_results if r['label'].startswith(strat_prefix)]
    strat_results.sort(key=lambda x: x['total_pnl'], reverse=True)

    print(f'\n{"=" * 120}')
    print(f'TOP 5 — {strat_name}')
    print(f'{"=" * 120}')
    print(f'{"#":>3s}  {"Strategy":55s}  {"Lot":>4s}  {"Trades":>6s}  {"WR%":>6s}  {"PF":>6s}  {"TotalPnL($)":>12s}  {"MaxDD($)":>10s}  {"AvgWin($)":>10s}  {"AvgLoss($)":>10s}  {"T/day":>5s}')
    print('-' * 145)
    for rank, r in enumerate(strat_results[:5], 1):
        marker = ' <<<' if r['total_pnl'] > 0 else ''
        print(f'{rank:>3d}  {r["label"]:55s}  {r["lot"]:>4.1f}  {r["trades"]:>6d}  {r["wr"]:>5.1f}%  {r["pf"]:>6.2f}  ${r["total_pnl"]:>10.2f}  ${r["max_dd"]:>9.2f}  ${r["avg_win"]:>9.2f}  ${r["avg_loss"]:>9.2f}  {r["tpd"]:>5.1f}{marker}')


# Daily breakdown for the overall best config
if all_results and all_results[0]['total_pnl'] > -999999:
    best = all_results[0]
    print(f'\n{"=" * 120}')
    print(f'DAILY BREAKDOWN — BEST OVERALL: {best["label"]} (lot={best["lot"]})')
    print(f'{"=" * 120}')
    print_daily_breakdown(best)

    # Also show daily breakdown for best of each strategy
    for strat_prefix, strat_name in [('BB_OFF', 'BB OFFSET'), ('RSI', 'RSI MEAN REVERSION'),
                                       ('ATR', 'ATR TRAILING STOP'), ('IES', 'IES MULTI-LAYER')]:
        strat_results = [r for r in all_results if r['label'].startswith(strat_prefix)]
        strat_results.sort(key=lambda x: x['total_pnl'], reverse=True)
        if strat_results:
            best_strat = strat_results[0]
            if best_strat['label'] != best['label'] or best_strat['lot'] != best['lot']:
                print(f'\n{"=" * 120}')
                print(f'DAILY BREAKDOWN — BEST {strat_name}: {best_strat["label"]} (lot={best_strat["lot"]})')
                print(f'{"=" * 120}')
                print_daily_breakdown(best_strat)


# Summary statistics
print(f'\n{"=" * 100}')
print('SUMMARY')
print(f'{"=" * 100}')
total_configs = len(all_results)
profitable = len([r for r in all_results if r['total_pnl'] > 0])
print(f'Total configurations tested: {total_configs}')
print(f'Profitable configurations:   {profitable} ({100*profitable/total_configs:.1f}%)')
print(f'Best PnL:  ${all_results[0]["total_pnl"]:.2f} ({all_results[0]["label"]}, lot={all_results[0]["lot"]})')
print(f'Worst PnL: ${all_results[-1]["total_pnl"]:.2f} ({all_results[-1]["label"]}, lot={all_results[-1]["lot"]})')

# Per-strategy summary
for strat_prefix, strat_name in [('BB_OFF', 'BB OFFSET'), ('RSI', 'RSI MEAN REVERSION'),
                                   ('ATR', 'ATR TRAILING STOP'), ('IES', 'IES MULTI-LAYER')]:
    strat_results = [r for r in all_results if r['label'].startswith(strat_prefix)]
    if strat_results:
        strat_prof = len([r for r in strat_results if r['total_pnl'] > 0])
        strat_best = max(strat_results, key=lambda x: x['total_pnl'])
        print(f'\n  {strat_name}:')
        print(f'    Configs: {len(strat_results)}, Profitable: {strat_prof} ({100*strat_prof/len(strat_results):.1f}%)')
        print(f'    Best: ${strat_best["total_pnl"]:.2f} | {strat_best["label"]} | lot={strat_best["lot"]}')

print('\nDONE')
