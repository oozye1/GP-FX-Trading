"""Backtest BB offset strategy on EURUSD 1min"""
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
print(f'Range: {df.Low.min():.5f} to {df.High.max():.5f}')

SPREAD = 0.00015  # 1.5 pip

def backtest_bb(df, bb_len=20, bb_std=2, offset=10, sl=0.0004, ema_thresh=0.0002, buy_only=False, lot=0.5):
    closes = df['Close'].values
    highs = df['High'].values
    lows = df['Low'].values
    trades = []
    in_trade = False
    cooldown = 0
    daily_pnl = {}

    for i in range(max(bb_len + offset, 60), len(closes)):
        date_key = str(df.index[i].date())
        if date_key not in daily_pnl:
            daily_pnl[date_key] = 0.0
        if daily_pnl[date_key] <= -400:
            if in_trade:
                exit_price = closes[i]
                pnl = (exit_price - entry_price) * (1 if direction == 'BUY' else -1) * lot * 100000
                trades.append({'dir': direction, 'pnl': pnl, 'bars': i - entry_bar, 'date': date_key})
                daily_pnl[date_key] += pnl
                in_trade = False
            continue
        if cooldown > 0:
            cooldown -= 1
            continue

        window = closes[i - bb_len - offset + 1: i - offset + 1]
        if len(window) < bb_len:
            continue
        mid_current = np.mean(closes[i - bb_len + 1: i + 1])
        mean = np.mean(window)
        std = np.std(window)
        off_upper = mean + bb_std * std
        off_lower = mean - bb_std * std

        alpha = 2 / 51
        ema = closes[i - 60]
        for j in range(i - 59, i + 1):
            ema = alpha * closes[j] + (1 - alpha) * ema
        ema_now = ema
        ema2 = closes[i - 60]
        for j in range(i - 59, i - 10 + 1):
            ema2 = alpha * closes[j] + (1 - alpha) * ema2
        ema_slope = ema_now - ema2

        price = closes[i]

        if in_trade:
            if direction == 'BUY':
                if lows[i] <= entry_price - sl:
                    pnl = -sl * lot * 100000
                    trades.append({'dir': 'BUY', 'pnl': pnl, 'bars': i - entry_bar, 'date': date_key})
                    daily_pnl[date_key] += pnl
                    in_trade = False
                    cooldown = 3
                elif price >= mid_current:
                    pnl = (mid_current - entry_price - SPREAD) * lot * 100000
                    trades.append({'dir': 'BUY', 'pnl': pnl, 'bars': i - entry_bar, 'date': date_key})
                    daily_pnl[date_key] += pnl
                    in_trade = False
                    cooldown = 3
                elif i - entry_bar >= 60:
                    pnl = (price - entry_price - SPREAD) * lot * 100000
                    trades.append({'dir': 'BUY', 'pnl': pnl, 'bars': 60, 'date': date_key})
                    daily_pnl[date_key] += pnl
                    in_trade = False
                    cooldown = 3
            else:
                if highs[i] >= entry_price + sl:
                    pnl = -sl * lot * 100000
                    trades.append({'dir': 'SELL', 'pnl': pnl, 'bars': i - entry_bar, 'date': date_key})
                    daily_pnl[date_key] += pnl
                    in_trade = False
                    cooldown = 3
                elif price <= mid_current:
                    pnl = (entry_price - mid_current - SPREAD) * lot * 100000
                    trades.append({'dir': 'SELL', 'pnl': pnl, 'bars': i - entry_bar, 'date': date_key})
                    daily_pnl[date_key] += pnl
                    in_trade = False
                    cooldown = 3
                elif i - entry_bar >= 60:
                    pnl = (entry_price - price - SPREAD) * lot * 100000
                    trades.append({'dir': 'SELL', 'pnl': pnl, 'bars': 60, 'date': date_key})
                    daily_pnl[date_key] += pnl
                    in_trade = False
                    cooldown = 3
        else:
            if price < off_lower and ema_slope > -ema_thresh:
                entry_price = price + SPREAD
                entry_bar = i
                direction = 'BUY'
                in_trade = True
            elif not buy_only and price > off_upper and ema_slope < ema_thresh:
                entry_price = price - SPREAD
                entry_bar = i
                direction = 'SELL'
                in_trade = True

    return trades, daily_pnl

results = []
for sl_pips in [3, 4, 5, 6, 8]:
    sl = sl_pips * 0.0001
    for ema_pips in [1, 1.5, 2, 3, 4]:
        ema_t = ema_pips * 0.0001
        for buy_only in [True, False]:
            for lot in [0.5, 1.0]:
                trades, daily_pnl = backtest_bb(df, sl=sl, ema_thresh=ema_t, buy_only=buy_only, lot=lot)
                if not trades:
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
                mode = 'BUY' if buy_only else 'BOTH'
                results.append({
                    'sl': sl_pips, 'ema': ema_pips, 'mode': mode, 'lot': lot,
                    'trades': len(pnls), 'wr': wr, 'total': total,
                    'avg_win': avg_win, 'avg_loss': avg_loss,
                    'worst_day': worst_day, 'best_day': best_day
                })

results.sort(key=lambda x: x['total'], reverse=True)
print(f'\nTop 15 EURUSD configs (3 weeks, $):')
print(f'{"SL":>3} {"EMA":>4} {"Mode":>4} {"Lot":>4} {"Trades":>6} {"WR%":>5} {"Total":>8} {"AvgWin":>7} {"AvgLoss":>8} {"WorstDay":>9} {"BestDay":>8}')
for r in results[:15]:
    print(f'{r["sl"]:>3} {r["ema"]:>4.1f} {r["mode"]:>4} {r["lot"]:>4.1f} {r["trades"]:>6} {r["wr"]:>5.1f} {r["total"]:>8.0f} {r["avg_win"]:>7.1f} {r["avg_loss"]:>8.1f} {r["worst_day"]:>9.0f} {r["best_day"]:>8.0f}')

# Daily breakdown for best config
best = results[0]
print(f'\nBest config daily breakdown (SL={best["sl"]} EMA={best["ema"]} {best["mode"]} lot={best["lot"]}):')
trades, daily_pnl = backtest_bb(df, sl=best['sl']*0.0001, ema_thresh=best['ema']*0.0001, buy_only=best['mode']=='BUY', lot=best['lot'])
for d in sorted(daily_pnl.keys()):
    day_trades = [t for t in trades if t['date'] == d]
    day_wins = len([t for t in day_trades if t['pnl'] > 0])
    print(f'  {d}: ${daily_pnl[d]:>8.0f} ({len(day_trades)} trades, {day_wins} wins)')
