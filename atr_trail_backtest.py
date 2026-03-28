"""Backtest ATR Trailing Stop strategy (Bruno Iarussi DIAMANTE) on EURUSD 1min
Trend following: ATR trailing stop with crossover signals
BUY when price crosses above trailing stop
SELL when price crosses below trailing stop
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

def calc_atr(highs, lows, closes, period):
    """Calculate ATR"""
    atr = np.full(len(closes), np.nan)
    tr = np.zeros(len(closes))
    tr[0] = highs[0] - lows[0]
    for i in range(1, len(closes)):
        tr[i] = max(highs[i] - lows[i], abs(highs[i] - closes[i-1]), abs(lows[i] - closes[i-1]))
    # SMA for first value, then EMA
    atr[period] = np.mean(tr[1:period+1])
    for i in range(period+1, len(closes)):
        atr[i] = (atr[i-1] * (period - 1) + tr[i]) / period
    return atr

def backtest_atr_trail(df, sensitivity=1, atr_period=10, sl_pips=None, lot=0.5):
    closes = df['Close'].values
    highs = df['High'].values
    lows = df['Low'].values

    atr = calc_atr(highs, lows, closes, atr_period)

    # Calculate trailing stop
    n = len(closes)
    trail = np.zeros(n)
    trail[atr_period] = closes[atr_period]

    for i in range(atr_period + 1, n):
        if np.isnan(atr[i]):
            trail[i] = trail[i-1]
            continue
        nLoss = sensitivity * atr[i]
        if closes[i] > trail[i-1] and closes[i-1] > trail[i-1]:
            trail[i] = max(trail[i-1], closes[i] - nLoss)
        elif closes[i] < trail[i-1] and closes[i-1] < trail[i-1]:
            trail[i] = min(trail[i-1], closes[i] + nLoss)
        elif closes[i] > trail[i-1]:
            trail[i] = closes[i] - nLoss
        else:
            trail[i] = closes[i] + nLoss

    # EMA(1) of close = close itself
    ema1 = closes.copy()

    trades = []
    in_trade = False
    daily_pnl = {}

    for i in range(atr_period + 2, n):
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

        # Crossover detection
        above_now = ema1[i] > trail[i]
        above_prev = ema1[i-1] > trail[i-1]
        below_now = ema1[i] < trail[i]
        below_prev = ema1[i-1] < trail[i-1]

        buy_signal = above_now and not above_prev and closes[i] > trail[i]
        sell_signal = below_now and not below_prev and closes[i] < trail[i]

        price = closes[i]

        if in_trade:
            # Check fixed SL if set
            if sl_pips is not None:
                sl = sl_pips * 0.0001
                if direction == 'BUY' and lows[i] <= entry_price - sl:
                    pnl = -sl * lot * 100000
                    trades.append({'dir': 'BUY', 'pnl': pnl, 'bars': i - entry_bar, 'date': date_key})
                    daily_pnl[date_key] += pnl
                    in_trade = False
                    # Check for immediate reversal entry
                    if sell_signal:
                        entry_price = price - SPREAD
                        entry_bar = i
                        direction = 'SELL'
                        in_trade = True
                    continue
                elif direction == 'SELL' and highs[i] >= entry_price + sl:
                    pnl = -sl * lot * 100000
                    trades.append({'dir': 'SELL', 'pnl': pnl, 'bars': i - entry_bar, 'date': date_key})
                    daily_pnl[date_key] += pnl
                    in_trade = False
                    if buy_signal:
                        entry_price = price + SPREAD
                        entry_bar = i
                        direction = 'BUY'
                        in_trade = True
                    continue

            # Exit on opposite signal
            if direction == 'BUY' and sell_signal:
                pnl = (price - entry_price - SPREAD) * lot * 100000
                trades.append({'dir': 'BUY', 'pnl': pnl, 'bars': i - entry_bar, 'date': date_key})
                daily_pnl[date_key] += pnl
                in_trade = False
                # Reverse into short
                entry_price = price - SPREAD
                entry_bar = i
                direction = 'SELL'
                in_trade = True
            elif direction == 'SELL' and buy_signal:
                pnl = (entry_price - price - SPREAD) * lot * 100000
                trades.append({'dir': 'SELL', 'pnl': pnl, 'bars': i - entry_bar, 'date': date_key})
                daily_pnl[date_key] += pnl
                in_trade = False
                # Reverse into long
                entry_price = price + SPREAD
                entry_bar = i
                direction = 'BUY'
                in_trade = True
        else:
            if buy_signal:
                entry_price = price + SPREAD
                entry_bar = i
                direction = 'BUY'
                in_trade = True
            elif sell_signal:
                entry_price = price - SPREAD
                entry_bar = i
                direction = 'SELL'
                in_trade = True

    return trades, daily_pnl

# Test combos
results = []
for sensitivity in [0.5, 1, 1.5, 2, 3]:
    for atr_period in [5, 10, 14, 20]:
        for sl_pips in [None, 3, 5, 8, 10]:
            for lot in [0.5, 1.0]:
                trades, daily_pnl = backtest_atr_trail(df, sensitivity=sensitivity, atr_period=atr_period, sl_pips=sl_pips, lot=lot)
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
                    'sens': sensitivity, 'atr': atr_period, 'sl': sl_str, 'lot': lot,
                    'trades': len(pnls), 'wr': wr, 'total': total,
                    'avg_win': avg_win, 'avg_loss': avg_loss,
                    'worst_day': worst_day, 'best_day': best_day
                })

results.sort(key=lambda x: x['total'], reverse=True)
print(f'\nTop 15 ATR Trailing Stop configs (EURUSD 3 weeks):')
print(f'{"Sens":>4} {"ATR":>4} {"SL":>4} {"Lot":>4} {"Trades":>6} {"WR%":>5} {"Total":>8} {"AvgWin":>7} {"AvgLoss":>8} {"WorstDay":>9} {"BestDay":>8}')
for r in results[:15]:
    print(f'{r["sens"]:>4.1f} {r["atr"]:>4} {r["sl"]:>4} {r["lot"]:>4.1f} {r["trades"]:>6} {r["wr"]:>5.1f} {r["total"]:>8.0f} {r["avg_win"]:>7.1f} {r["avg_loss"]:>8.1f} {r["worst_day"]:>9.0f} {r["best_day"]:>8.0f}')

print(f'\nBottom 5 (worst):')
for r in results[-5:]:
    print(f'{r["sens"]:>4.1f} {r["atr"]:>4} {r["sl"]:>4} {r["lot"]:>4.1f} {r["trades"]:>6} {r["wr"]:>5.1f} {r["total"]:>8.0f} {r["avg_win"]:>7.1f} {r["avg_loss"]:>8.1f} {r["worst_day"]:>9.0f} {r["best_day"]:>8.0f}')

# Daily breakdown for best
if results:
    best = results[0]
    sl_val = int(best['sl']) if best['sl'] != 'none' else None
    print(f'\nBest config daily breakdown (Sens={best["sens"]} ATR={best["atr"]} SL={best["sl"]} lot={best["lot"]}):')
    trades, daily_pnl = backtest_atr_trail(df, sensitivity=best['sens'], atr_period=best['atr'], sl_pips=sl_val, lot=best['lot'])
    for d in sorted(daily_pnl.keys()):
        day_trades = [t for t in trades if t['date'] == d]
        day_wins = len([t for t in day_trades if t['pnl'] > 0])
        print(f'  {d}: ${daily_pnl[d]:>8.0f} ({len(day_trades)} trades, {day_wins} wins)')
