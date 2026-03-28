"""Search for ANY profitable 1-min EURUSD strategy."""
import pandas as pd, numpy as np, sys
sys.stdout.reconfigure(line_buffering=True)

PIP = 0.0001

df = pd.read_csv('EURUSD_1min.csv')
df['time'] = pd.to_datetime(df['time'], utc=True)
df = df.set_index('time')
df = df.rename(columns={'open':'Open','high':'High','low':'Low','close':'Close'})
print(f'Loaded {len(df)} bars', flush=True)

close = df['Close'].values
high = df['High'].values
low = df['Low'].values
op = df['Open'].values

# Pre-compute indicators
sma20 = pd.Series(close).rolling(20).mean().values
std20 = pd.Series(close).rolling(20).std().values
upper_bb = sma20 + 2*std20
lower_bb = sma20 - 2*std20
ema20 = pd.Series(close).ewm(span=20).mean().values
ema50 = pd.Series(close).ewm(span=50).mean().values

delta = pd.Series(close).diff()
gain = delta.clip(lower=0).rolling(14).mean()
loss_s = (-delta.clip(upper=0)).rolling(14).mean()
rs = gain/loss_s
rsi = (100 - 100/(1+rs)).values

body = close - op
body_pips = body / PIP


def simulate(signals, tp, sl, cooldown_bars):
    """Given array of signals (1=buy, -1=sell, 0=nothing), simulate."""
    trades = []
    cd = 0
    spread = 0.3

    for i in range(len(signals) - 60):
        if cd > 0:
            cd -= 1
            continue
        if signals[i] == 0:
            continue

        direction = signals[i]
        if direction == 1:  # BUY
            entry = close[i] + spread * PIP
            tp_price = entry + tp * PIP
            sl_price = entry - sl * PIP
        else:  # SELL
            entry = close[i] - spread * PIP
            tp_price = entry - tp * PIP
            sl_price = entry + sl * PIP

        pnl = 0
        for j in range(1, 60):
            if i+j >= len(close):
                break
            if direction == 1:
                if high[i+j] >= tp_price:
                    pnl = tp - spread; break
                if low[i+j] <= sl_price:
                    pnl = -sl - spread; break
            else:
                if low[i+j] <= tp_price:
                    pnl = tp - spread; break
                if high[i+j] >= sl_price:
                    pnl = -sl - spread; break

        if pnl != 0:
            trades.append(pnl)
            cd = cooldown_bars

    if len(trades) < 20:
        return None
    trades = np.array(trades)
    wins = np.sum(trades > 0)
    days = max((df.index[-1] - df.index[0]).days, 1)
    cumsum = np.cumsum(trades)
    dd = np.max(np.maximum.accumulate(cumsum) - cumsum)
    return {
        'pnl': round(np.sum(trades), 1),
        'trades': len(trades),
        'tpd': round(len(trades)/days, 1),
        'wr': round(100*wins/len(trades), 1),
        'pf': round(np.sum(trades[trades>0]) / max(abs(np.sum(trades[trades<0])), 0.01), 2),
        'dd': round(dd, 1),
    }


all_results = []

# ── Strategy 1: BB Breakout ──
print('\n--- BB BREAKOUT ---', flush=True)
for min_bar in [1.5, 2.0, 3.0, 4.0]:
    signals = np.zeros(len(close))
    for i in range(25, len(close)):
        if np.isnan(upper_bb[i]):
            continue
        rng = (high[i] - low[i]) / PIP
        if close[i] > upper_bb[i] and body[i] > 0 and rng > min_bar:
            signals[i] = 1
        elif close[i] < lower_bb[i] and body[i] < 0 and rng > min_bar:
            signals[i] = -1

    for tp in [3,4,5,6,8]:
        for sl in [2,3]:
            for cd in [5, 10, 15]:
                r = simulate(signals, tp, sl, cd)
                if r and r['pnl'] > 0:
                    all_results.append(('BB_BREAK', tp, sl, f'bar>{min_bar}', cd, r))

# ── Strategy 2: EMA Trend Following ──
print('--- EMA TREND ---', flush=True)
for ema_gap in [1, 2, 3, 5]:
    signals = np.zeros(len(close))
    for i in range(55, len(close)):
        if np.isnan(rsi[i]):
            continue
        trend = (ema20[i] - ema50[i]) / PIP
        if trend > ema_gap and rsi[i] > 50 and rsi[i] < 70 and body[i] > 0:
            signals[i] = 1
        elif trend < -ema_gap and rsi[i] < 50 and rsi[i] > 30 and body[i] < 0:
            signals[i] = -1

    for tp in [3,4,5,6,8]:
        for sl in [2,3,4]:
            for cd in [5, 10, 15]:
                r = simulate(signals, tp, sl, cd)
                if r and r['pnl'] > 0:
                    all_results.append(('EMA_TREND', tp, sl, f'gap>{ema_gap}', cd, r))

# ── Strategy 3: RSI Extreme ──
print('--- RSI EXTREME ---', flush=True)
for rsi_th in [15, 20, 25]:
    signals = np.zeros(len(close))
    for i in range(55, len(close)):
        if np.isnan(rsi[i]):
            continue
        if rsi[i] < rsi_th and body[i] > 0:
            signals[i] = 1
        elif rsi[i] > (100-rsi_th) and body[i] < 0:
            signals[i] = -1

    for tp in [3,4,5,6,8]:
        for sl in [2,3,4]:
            for cd in [5, 10, 15]:
                r = simulate(signals, tp, sl, cd)
                if r and r['pnl'] > 0:
                    all_results.append(('RSI_EXT', tp, sl, f'rsi<{rsi_th}', cd, r))

# ── Strategy 4: Big Bar Reversal ──
print('--- BIG BAR REVERSAL ---', flush=True)
for min_big in [3, 4, 5, 6]:
    signals = np.zeros(len(close))
    for i in range(1, len(close)):
        prev = body_pips[i-1]
        cur = body_pips[i]
        if prev < -min_big and cur > 0:
            signals[i] = 1
        elif prev > min_big and cur < 0:
            signals[i] = -1

    for tp in [3,4,5,6,8]:
        for sl in [2,3,4]:
            for cd in [5, 10, 15]:
                r = simulate(signals, tp, sl, cd)
                if r and r['pnl'] > 0:
                    all_results.append(('BIG_REV', tp, sl, f'big>{min_big}', cd, r))

# ── Strategy 5: Consecutive Bars (momentum) ──
print('--- CONSECUTIVE BARS ---', flush=True)
for n_consec in [3, 4, 5]:
    signals = np.zeros(len(close))
    for i in range(n_consec, len(close)):
        # N consecutive bullish bars = momentum buy
        all_bull = all(body[i-j] > 0 for j in range(n_consec))
        all_bear = all(body[i-j] < 0 for j in range(n_consec))
        if all_bull:
            signals[i] = 1
        elif all_bear:
            signals[i] = -1

    for tp in [3,4,5,6,8]:
        for sl in [2,3,4]:
            for cd in [5, 10, 15]:
                r = simulate(signals, tp, sl, cd)
                if r and r['pnl'] > 0:
                    all_results.append(('CONSEC', tp, sl, f'n={n_consec}', cd, r))

# ── Strategy 6: Range Breakout (high/low of last N bars) ──
print('--- RANGE BREAKOUT ---', flush=True)
for lookback in [10, 15, 20, 30]:
    signals = np.zeros(len(close))
    for i in range(lookback, len(close)):
        recent_high = np.max(high[i-lookback:i])
        recent_low = np.min(low[i-lookback:i])
        if close[i] > recent_high and body[i] > 0:
            signals[i] = 1
        elif close[i] < recent_low and body[i] < 0:
            signals[i] = -1

    for tp in [3,4,5,6,8]:
        for sl in [2,3,4]:
            for cd in [10, 15, 20]:
                r = simulate(signals, tp, sl, cd)
                if r and r['pnl'] > 0:
                    all_results.append(('RNG_BREAK', tp, sl, f'lb={lookback}', cd, r))


print(f'\n{"=" * 90}', flush=True)
print(f'TOTAL PROFITABLE: {len(all_results)}', flush=True)

if all_results:
    all_results.sort(key=lambda x: x[5]['pf'], reverse=True)
    print(f'\nTop 20 by Profit Factor:', flush=True)
    for name, tp, sl, params, cd, r in all_results[:20]:
        print(f'{name:12s} TP={tp} SL={sl} {params:12s} cd={cd}: PnL={r["pnl"]:>7}p | {r["trades"]:>4}T | {r["tpd"]}T/d | WR={r["wr"]}% | PF={r["pf"]} | DD={r["dd"]}p', flush=True)

    all_results.sort(key=lambda x: x[5]['pnl'], reverse=True)
    print(f'\nTop 20 by PnL:', flush=True)
    for name, tp, sl, params, cd, r in all_results[:20]:
        print(f'{name:12s} TP={tp} SL={sl} {params:12s} cd={cd}: PnL={r["pnl"]:>7}p | {r["trades"]:>4}T | {r["tpd"]}T/d | WR={r["wr"]}% | PF={r["pf"]} | DD={r["dd"]}p', flush=True)
else:
    print('\nNO PROFITABLE STRATEGIES FOUND ON 1-MIN EURUSD', flush=True)

print('\nDONE', flush=True)
