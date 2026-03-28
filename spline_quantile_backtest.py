"""Backtest Spline Quantile Regression Channel on EURUSD 1min
Implements cubic spline quantile regression with IRLS solver
Trade: price below lower quantile = BUY, above upper = SELL
Exit: price returns to median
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

def get_design_matrix(n, k_count):
    """Cubic spline basis matrix"""
    cols = 4 + k_count
    X = np.zeros((n, cols))
    knots = [(i + 1) / (k_count + 1) for i in range(k_count)]
    for i in range(n):
        x = i / max(1, n - 1)
        X[i, 0] = 1.0
        X[i, 1] = x
        X[i, 2] = x ** 2
        X[i, 3] = x ** 3
        for j, knot in enumerate(knots):
            X[i, 4 + j] = max(0, x - knot) ** 3
    return X

def solve_quantile_regression(X, y, tau, iters=50):
    """IRLS solver for quantile regression"""
    n, p = X.shape
    # Initial OLS with ridge
    XtX = X.T @ X + np.eye(p) * 1e-4
    try:
        beta = np.linalg.solve(XtX, X.T @ y)
    except:
        beta = np.zeros(p)
        beta[0] = np.mean(y)

    for _ in range(iters):
        y_pred = X @ beta
        residuals = y - y_pred
        weights = np.where(residuals > 0, tau, 1 - tau) / np.maximum(np.abs(residuals), 1e-6)
        W = np.diag(weights)
        XtWX = X.T @ W @ X + np.eye(p) * 1e-4
        try:
            beta = np.linalg.solve(XtWX, X.T @ W @ y)
        except:
            break
    return beta

def calc_spline_channels(closes, lookback, knots, upper_q, lower_q, mid_q, iters=50):
    """Calculate spline quantile channels for all bars"""
    n = len(closes)
    upper = np.full(n, np.nan)
    lower = np.full(n, np.nan)
    mid = np.full(n, np.nan)

    X = get_design_matrix(lookback, knots)

    for i in range(lookback, n):
        y_raw = closes[i - lookback:i]
        mu = np.mean(y_raw)
        sigma = max(np.std(y_raw), 1e-8)
        y_std = (y_raw - mu) / sigma

        b_up = solve_quantile_regression(X, y_std, upper_q, iters)
        b_lo = solve_quantile_regression(X, y_std, lower_q, iters)
        b_mid = solve_quantile_regression(X, y_std, mid_q, iters)

        # Use the last fitted value (current bar)
        upper[i] = (X[-1] @ b_up) * sigma + mu
        lower[i] = (X[-1] @ b_lo) * sigma + mu
        mid[i] = (X[-1] @ b_mid) * sigma + mu

    return upper, lower, mid

def backtest_spline(df, lookback=100, knots=3, upper_q=0.95, lower_q=0.05, mid_q=0.5,
                    sl_pips=None, ema_thresh=None, lot=0.5):
    closes = df['Close'].values
    highs = df['High'].values
    lows = df['Low'].values

    print(f'  Calculating spline channels (lookback={lookback}, knots={knots})...')
    upper, lower, mid = calc_spline_channels(closes, lookback, knots, upper_q, lower_q, mid_q, iters=30)
    print(f'  Done.')

    trades = []
    in_trade = False
    cooldown = 0
    daily_pnl = {}

    # Optional EMA filter
    ema50 = np.full(len(closes), np.nan)
    alpha = 2 / 51
    ema50[60] = np.mean(closes[:61])
    for i in range(61, len(closes)):
        ema50[i] = alpha * closes[i] + (1 - alpha) * ema50[i-1]

    for i in range(lookback + 10, len(closes)):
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

        if np.isnan(upper[i]) or np.isnan(lower[i]) or np.isnan(mid[i]):
            continue

        price = closes[i]

        # EMA slope filter
        if ema_thresh is not None and not np.isnan(ema50[i]) and not np.isnan(ema50[i-10]):
            ema_slope = ema50[i] - ema50[i-10]
        else:
            ema_slope = 0

        if in_trade:
            if sl_pips is not None:
                sl = sl_pips * 0.0001
                if direction == 'BUY' and lows[i] <= entry_price - sl:
                    pnl = -sl * lot * 100000
                    trades.append({'dir': 'BUY', 'pnl': pnl, 'bars': i - entry_bar, 'date': date_key})
                    daily_pnl[date_key] += pnl
                    in_trade = False
                    cooldown = 3
                    continue
                elif direction == 'SELL' and highs[i] >= entry_price + sl:
                    pnl = -sl * lot * 100000
                    trades.append({'dir': 'SELL', 'pnl': pnl, 'bars': i - entry_bar, 'date': date_key})
                    daily_pnl[date_key] += pnl
                    in_trade = False
                    cooldown = 3
                    continue

            if direction == 'BUY' and price >= mid[i]:
                pnl = (mid[i] - entry_price - SPREAD) * lot * 100000
                trades.append({'dir': 'BUY', 'pnl': pnl, 'bars': i - entry_bar, 'date': date_key})
                daily_pnl[date_key] += pnl
                in_trade = False
                cooldown = 3
            elif direction == 'SELL' and price <= mid[i]:
                pnl = (entry_price - mid[i] - SPREAD) * lot * 100000
                trades.append({'dir': 'SELL', 'pnl': pnl, 'bars': i - entry_bar, 'date': date_key})
                daily_pnl[date_key] += pnl
                in_trade = False
                cooldown = 3
            elif i - entry_bar >= 60:
                if direction == 'BUY':
                    pnl = (price - entry_price - SPREAD) * lot * 100000
                else:
                    pnl = (entry_price - price - SPREAD) * lot * 100000
                trades.append({'dir': direction, 'pnl': pnl, 'bars': 60, 'date': date_key})
                daily_pnl[date_key] += pnl
                in_trade = False
                cooldown = 3
        else:
            if price < lower[i]:
                if ema_thresh is None or ema_slope > -ema_thresh:
                    entry_price = price + SPREAD
                    entry_bar = i
                    direction = 'BUY'
                    in_trade = True
            elif price > upper[i]:
                if ema_thresh is None or ema_slope < ema_thresh:
                    entry_price = price - SPREAD
                    entry_bar = i
                    direction = 'SELL'
                    in_trade = True

    return trades, daily_pnl

# Test configs — spline is slow so fewer combos
results = []
for lookback in [50, 100, 150]:
    for knots in [2, 3, 5]:
        for sl_pips in [None, 4, 6]:
            for lot in [0.5, 1.0]:
                print(f'Testing lookback={lookback} knots={knots} sl={sl_pips} lot={lot}')
                trades, daily_pnl = backtest_spline(df, lookback=lookback, knots=knots, sl_pips=sl_pips, lot=lot)
                if len(trades) < 5:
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
                results.append({
                    'lb': lookback, 'knots': knots, 'sl': str(sl_pips) if sl_pips else 'none', 'lot': lot,
                    'trades': len(pnls), 'wr': wr, 'total': total,
                    'avg_win': avg_win, 'avg_loss': avg_loss,
                    'worst_day': worst_day, 'best_day': best_day
                })

results.sort(key=lambda x: x['total'], reverse=True)
print(f'\nTop 10 Spline Quantile configs (EURUSD 3 weeks):')
print(f'{"LB":>4} {"Knots":>5} {"SL":>4} {"Lot":>4} {"Trades":>6} {"WR%":>5} {"Total":>8} {"AvgWin":>7} {"AvgLoss":>8} {"WorstDay":>9} {"BestDay":>8}')
for r in results[:10]:
    print(f'{r["lb"]:>4} {r["knots"]:>5} {r["sl"]:>4} {r["lot"]:>4.1f} {r["trades"]:>6} {r["wr"]:>5.1f} {r["total"]:>8.0f} {r["avg_win"]:>7.1f} {r["avg_loss"]:>8.1f} {r["worst_day"]:>9.0f} {r["best_day"]:>8.0f}')

if results:
    best = results[0]
    sl_val = int(best['sl']) if best['sl'] != 'none' else None
    print(f'\nBest config daily breakdown (LB={best["lb"]} Knots={best["knots"]} SL={best["sl"]} lot={best["lot"]}):')
    trades, daily_pnl = backtest_spline(df, lookback=best['lb'], knots=best['knots'], sl_pips=sl_val, lot=best['lot'])
    for d in sorted(daily_pnl.keys()):
        day_trades = [t for t in trades if t['date'] == d]
        day_wins = len([t for t in day_trades if t['pnl'] > 0])
        print(f'  {d}: ${daily_pnl[d]:>8.0f} ({len(day_trades)} trades, {day_wins} wins)')
