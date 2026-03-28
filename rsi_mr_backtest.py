"""Backtest RSI Mean Reversion on EURUSD 1min
RSI(3), oversold crossover = BUY, overbought crossunder = SELL
Exit: opposite signal closes position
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

SPREAD = 0.00015  # 1.5 pip

def calc_rsi(closes, period):
    """Calculate RSI array"""
    rsi = np.full(len(closes), np.nan)
    deltas = np.diff(closes)
    gains = np.where(deltas > 0, deltas, 0)
    losses = np.where(deltas < 0, -deltas, 0)

    avg_gain = np.mean(gains[:period])
    avg_loss = np.mean(losses[:period])

    for i in range(period, len(deltas)):
        avg_gain = (avg_gain * (period - 1) + gains[i]) / period
        avg_loss = (avg_loss * (period - 1) + losses[i]) / period
        if avg_loss == 0:
            rsi[i + 1] = 100
        else:
            rs = avg_gain / avg_loss
            rsi[i + 1] = 100 - (100 / (1 + rs))
    return rsi

def backtest_rsi(df, rsi_period=3, oversold=40, overbought=70, sl_pips=None, lot=0.5):
    closes = df['Close'].values
    highs = df['High'].values
    lows = df['Low'].values
    rsi = calc_rsi(closes, rsi_period)

    trades = []
    in_trade = False
    daily_pnl = {}

    for i in range(rsi_period + 2, len(closes)):
        date_key = str(df.index[i].date())
        if date_key not in daily_pnl:
            daily_pnl[date_key] = 0.0

        # FTMO protection
        if daily_pnl[date_key] <= -400:
            if in_trade:
                exit_price = closes[i]
                pnl = (exit_price - entry_price) * (1 if direction == 'BUY' else -1) * lot * 100000
                trades.append({'dir': direction, 'pnl': pnl, 'bars': i - entry_bar, 'date': date_key})
                daily_pnl[date_key] += pnl
                in_trade = False
            continue

        if np.isnan(rsi[i]) or np.isnan(rsi[i-1]):
            continue

        price = closes[i]

        # Crossover/crossunder detection
        long_signal = rsi[i-1] < oversold and rsi[i] >= oversold   # cross above oversold
        short_signal = rsi[i-1] > overbought and rsi[i] <= overbought  # cross below overbought

        if in_trade:
            # Check SL if set
            if sl_pips is not None:
                sl = sl_pips * 0.0001
                if direction == 'BUY' and lows[i] <= entry_price - sl:
                    pnl = -sl * lot * 100000
                    trades.append({'dir': 'BUY', 'pnl': pnl, 'bars': i - entry_bar, 'date': date_key})
                    daily_pnl[date_key] += pnl
                    in_trade = False
                    continue
                elif direction == 'SELL' and highs[i] >= entry_price + sl:
                    pnl = -sl * lot * 100000
                    trades.append({'dir': 'SELL', 'pnl': pnl, 'bars': i - entry_bar, 'date': date_key})
                    daily_pnl[date_key] += pnl
                    in_trade = False
                    continue

            # Exit on opposite signal
            if direction == 'BUY' and short_signal:
                pnl = (price - entry_price - SPREAD) * lot * 100000
                trades.append({'dir': 'BUY', 'pnl': pnl, 'bars': i - entry_bar, 'date': date_key})
                daily_pnl[date_key] += pnl
                in_trade = False
                # Also enter short
                entry_price = price - SPREAD
                entry_bar = i
                direction = 'SELL'
                in_trade = True
            elif direction == 'SELL' and long_signal:
                pnl = (entry_price - price - SPREAD) * lot * 100000
                trades.append({'dir': 'SELL', 'pnl': pnl, 'bars': i - entry_bar, 'date': date_key})
                daily_pnl[date_key] += pnl
                in_trade = False
                # Also enter long
                entry_price = price + SPREAD
                entry_bar = i
                direction = 'BUY'
                in_trade = True
        else:
            if long_signal:
                entry_price = price + SPREAD
                entry_bar = i
                direction = 'BUY'
                in_trade = True
            elif short_signal:
                entry_price = price - SPREAD
                entry_bar = i
                direction = 'SELL'
                in_trade = True

    return trades, daily_pnl

# Test combos
results = []
for rsi_period in [2, 3, 4, 5]:
    for oversold in [20, 25, 30, 35, 40]:
        for overbought in [60, 65, 70, 75, 80]:
            for sl_pips in [None, 3, 5, 8]:
                for lot in [0.5, 1.0]:
                    trades, daily_pnl = backtest_rsi(df, rsi_period=rsi_period, oversold=oversold, overbought=overbought, sl_pips=sl_pips, lot=lot)
                    if len(trades) < 10:
                        continue
                    pnls = [t['pnl'] for t in trades]
                    wins = [p for p in pnls if p > 0]
                    losses = [p for p in pnls if p <= 0]
                    total = sum(pnls)
                    wr = len(wins)/len(pnls)*100
                    avg_win = np.mean(wins) if wins else 0
                    avg_loss = np.mean(losses) if losses else 0
                    worst_day = min(daily_pnl.values()) if daily_pnl else 0
                    best_day = max(daily_pnl.values()) if daily_pnl else 0
                    sl_str = str(sl_pips) if sl_pips else 'none'
                    results.append({
                        'rsi': rsi_period, 'os': oversold, 'ob': overbought, 'sl': sl_str, 'lot': lot,
                        'trades': len(pnls), 'wr': wr, 'total': total,
                        'avg_win': avg_win, 'avg_loss': avg_loss,
                        'worst_day': worst_day, 'best_day': best_day
                    })

results.sort(key=lambda x: x['total'], reverse=True)
print(f'\nTop 15 RSI Mean Reversion configs (EURUSD 3 weeks):')
print(f'{"RSI":>3} {"OS":>3} {"OB":>3} {"SL":>4} {"Lot":>4} {"Trades":>6} {"WR%":>5} {"Total":>8} {"AvgWin":>7} {"AvgLoss":>8} {"WorstDay":>9} {"BestDay":>8}')
for r in results[:15]:
    print(f'{r["rsi"]:>3} {r["os"]:>3} {r["ob"]:>3} {r["sl"]:>4} {r["lot"]:>4.1f} {r["trades"]:>6} {r["wr"]:>5.1f} {r["total"]:>8.0f} {r["avg_win"]:>7.1f} {r["avg_loss"]:>8.1f} {r["worst_day"]:>9.0f} {r["best_day"]:>8.0f}')

print(f'\nBottom 5 (worst):')
for r in results[-5:]:
    print(f'{r["rsi"]:>3} {r["os"]:>3} {r["ob"]:>3} {r["sl"]:>4} {r["lot"]:>4.1f} {r["trades"]:>6} {r["wr"]:>5.1f} {r["total"]:>8.0f} {r["avg_win"]:>7.1f} {r["avg_loss"]:>8.1f} {r["worst_day"]:>9.0f} {r["best_day"]:>8.0f}')

# Daily breakdown for best
if results:
    best = results[0]
    sl_val = int(best['sl']) if best['sl'] != 'none' else None
    print(f'\nBest config daily breakdown (RSI={best["rsi"]} OS={best["os"]} OB={best["ob"]} SL={best["sl"]} lot={best["lot"]}):')
    trades, daily_pnl = backtest_rsi(df, rsi_period=best['rsi'], oversold=best['os'], overbought=best['ob'], sl_pips=sl_val, lot=best['lot'])
    for d in sorted(daily_pnl.keys()):
        day_trades = [t for t in trades if t['date'] == d]
        day_wins = len([t for t in day_trades if t['pnl'] > 0])
        print(f'  {d}: ${daily_pnl[d]:>8.0f} ({len(day_trades)} trades, {day_wins} wins)')
