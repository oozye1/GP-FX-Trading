"""Backtest: BB offset +10 strategy on XAUUSD 1-min
Rules:
  - BB(20, 2) shifted forward 10 bars (i.e. compare price to BB from 10 bars ago)
  - Price drops below offset lower BB → BUY
  - Price rises above offset upper BB → SELL
  - Exit when price returns to current middle BB
"""
import sys
sys.stdout.reconfigure(line_buffering=True)

import pandas as pd
import numpy as np
import MetaTrader5 as mt5
from datetime import datetime, timezone, timedelta

print('Downloading XAUUSD 1-min data from MT5...')
mt5.initialize()

all_dfs = []
start = datetime(2025, 12, 1, tzinfo=timezone.utc)
end = datetime(2026, 3, 18, tzinfo=timezone.utc)
current = start
while current < end:
    chunk_end = min(current + timedelta(days=20), end)
    rates = mt5.copy_rates_range('XAUUSD', mt5.TIMEFRAME_M1, current, chunk_end)
    if rates is not None and len(rates) > 0:
        d = pd.DataFrame(rates)
        all_dfs.append(d)
        print(f'  {current.date()} to {chunk_end.date()}: {len(d)} bars')
    current = chunk_end

mt5.shutdown()

df = pd.concat(all_dfs, ignore_index=True)
df['time'] = pd.to_datetime(df['time'], unit='s', utc=True)
df = df.set_index('time')
df = df.rename(columns={'open': 'Open', 'high': 'High', 'low': 'Low', 'close': 'Close'})
df = df[~df.index.duplicated()].sort_index()
print(f'Total: {len(df)} bars, {df.index[0]} to {df.index[-1]}')

# Build BB
BB_LEN = 20
BB_STD = 2
OFFSET = 10

close = df['Close'].values
high = df['High'].values
low = df['Low'].values

sma = pd.Series(close).rolling(BB_LEN).mean().values
std = pd.Series(close).rolling(BB_LEN).std().values
upper = sma + BB_STD * std
lower = sma - BB_STD * std
middle = sma

# Offset +10: shift bands forward by 10, meaning at bar i we compare price to BB from bar i-10
# (the band plotted at bar i was calculated at bar i-10)
offset_upper = np.full(len(close), np.nan)
offset_lower = np.full(len(close), np.nan)
offset_upper[OFFSET:] = upper[:-OFFSET]
offset_lower[OFFSET:] = lower[:-OFFSET]

PIP = 0.01  # Gold pip
SPREAD = 0.30  # $0.30 spread on gold

print(f'\nBB settings: length={BB_LEN}, stddev={BB_STD}, offset=+{OFFSET}')
print(f'Spread: ${SPREAD}')

# Backtest
MAX_HOLD = 60  # max 60 min hold

# Test multiple SL values and direction filters
for SL_DOLLARS, DIRECTIONS, MIN_PEN in [
    (6, ['BUY', 'SELL'], 3), (6, ['BUY'], 3), (6, ['BUY', 'SELL'], 2),
    (6, ['BUY'], 2), (8, ['BUY', 'SELL'], 3), (8, ['BUY'], 3),
    (5, ['BUY', 'SELL'], 3), (5, ['BUY'], 3),
    (6, ['BUY', 'SELL'], 5), (6, ['BUY'], 5),
    (3, ['BUY', 'SELL'], 3), (3, ['BUY'], 3),
]:
    trades = []
    in_trade = False
    entry_price = 0
    direction = None
    entry_bar = 0
    entry_time = None
    sl_label = f'SL=${SL_DOLLARS}' if SL_DOLLARS < 999 else 'NO SL'
    dir_label = '+'.join(DIRECTIONS)
    pen_label = f'pen>=${MIN_PEN}'

    for i in range(OFFSET + BB_LEN, len(close)):
        if np.isnan(offset_upper[i]) or np.isnan(offset_lower[i]) or np.isnan(middle[i]):
            continue

        if in_trade:
            bars_held = i - entry_bar
            pnl = 0
            exit_reason = None

            if direction == 'BUY':
                # Check SL first
                unrealised = close[i] - entry_price
                if SL_DOLLARS < 999 and unrealised <= -SL_DOLLARS:
                    pnl = -SL_DOLLARS - SPREAD
                    exit_reason = 'stop_loss'
                elif close[i] >= middle[i]:
                    pnl = (close[i] - entry_price) - SPREAD
                    exit_reason = 'middle_bb'
                elif bars_held >= MAX_HOLD:
                    pnl = (close[i] - entry_price) - SPREAD
                    exit_reason = 'max_hold'
            else:  # SELL
                unrealised = entry_price - close[i]
                if SL_DOLLARS < 999 and unrealised <= -SL_DOLLARS:
                    pnl = -SL_DOLLARS - SPREAD
                    exit_reason = 'stop_loss'
                elif close[i] <= middle[i]:
                    pnl = (entry_price - close[i]) - SPREAD
                    exit_reason = 'middle_bb'
                elif bars_held >= MAX_HOLD:
                    pnl = (entry_price - close[i]) - SPREAD
                    exit_reason = 'max_hold'

            if exit_reason:
                trades.append({
                    'entry_time': entry_time,
                    'exit_time': df.index[i],
                    'direction': direction,
                    'entry': entry_price,
                    'exit': close[i],
                    'pnl_dollars': pnl,
                    'bars': bars_held,
                    'reason': exit_reason,
                })
                in_trade = False

        else:
            # Entry: price below offset lower BB → BUY (with min penetration)
            if 'BUY' in DIRECTIONS and close[i] < offset_lower[i] and (offset_lower[i] - close[i]) >= MIN_PEN:
                in_trade = True
                direction = 'BUY'
                entry_price = close[i]
                entry_bar = i
                entry_time = df.index[i]

            # Entry: price above offset upper BB → SELL (with min penetration)
            elif 'SELL' in DIRECTIONS and close[i] > offset_upper[i] and (close[i] - offset_upper[i]) >= MIN_PEN:
                in_trade = True
                direction = 'SELL'
                entry_price = close[i]
                entry_bar = i
                entry_time = df.index[i]

    trades_df = pd.DataFrame(trades)
    if len(trades_df) == 0:
        print(f'  {dir_label:9s} {sl_label:8s}: No trades')
        continue

    wins = trades_df[trades_df['pnl_dollars'] > 0]
    losses = trades_df[trades_df['pnl_dollars'] <= 0]
    total_pnl = trades_df['pnl_dollars'].sum()
    days = (df.index[-1] - df.index[0]).days
    gross_win = wins['pnl_dollars'].sum() if len(wins) > 0 else 0
    gross_loss = abs(losses['pnl_dollars'].sum()) if len(losses) > 0 else 0.01
    pf = gross_win / gross_loss
    cumsum = trades_df['pnl_dollars'].cumsum()
    peak = cumsum.cummax()
    dd = (peak - cumsum).max()
    avg_win = wins['pnl_dollars'].mean() if len(wins) > 0 else 0
    avg_loss = losses['pnl_dollars'].mean() if len(losses) > 0 else 0

    marker = ' <<<' if total_pnl > 0 else ''
    print(f'  {dir_label:9s} {sl_label:8s} {pen_label:8s}: {len(trades_df):4d}T  WR={100*len(wins)/len(trades_df):5.1f}%  PnL=${total_pnl:8.2f}  PF={pf:.2f}  DD=${dd:7.2f}  AvgW=${avg_win:5.2f}  AvgL=${avg_loss:6.2f}  T/day={len(trades_df)/days:.1f}{marker}')

    if total_pnl > 0:
        trades_df['month'] = trades_df['entry_time'].dt.tz_localize(None).dt.to_period('M')
        for month, group in trades_df.groupby('month'):
            m_wins = (group['pnl_dollars'] > 0).sum()
            m_pnl = group['pnl_dollars'].sum()
            print(f'    {month}: {len(group)}T, {m_wins}W ({100*m_wins/len(group):.0f}%), PnL=${m_pnl:.2f}')
        print(f'    >>> At 0.1 lot: Total=${total_pnl*10:.0f}, AvgWin=${avg_win*10:.0f}, AvgLoss=${avg_loss*10:.0f}')

print('\nDONE')
