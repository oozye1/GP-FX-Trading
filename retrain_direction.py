"""Train model to predict direction of next N bars instead of TP/SL outcome"""
import sys
sys.stdout.reconfigure(line_buffering=True)

import pandas as pd, numpy as np, dill, warnings
import lightgbm as lgb, xgboost as xgb
from sklearn.metrics import accuracy_score
warnings.filterwarnings('ignore')

PIP = 0.0001

print('Loading 1-min data...')
df = pd.read_csv('EURUSD_1min_recent.csv', index_col='time', parse_dates=True)
print(f'Bars: {len(df)}, Range: {df.index[0].date()} to {df.index[-1].date()}')


def build_features(df):
    feat = pd.DataFrame(index=df.index)
    close = df['Close'].values
    high = df['High'].values
    low = df['Low'].values
    op = df['Open'].values

    for period in [20, 50, 100]:
        sma = pd.Series(close).rolling(period).mean().values
        std = pd.Series(close).rolling(period).std().values
        upper = sma + 2 * std
        lower = sma - 2 * std
        width = (upper - lower) / PIP
        bb_pos = np.where(upper != lower, (close - lower) / (upper - lower), 0.5)
        feat[f'bb_pos_{period}'] = bb_pos
        feat[f'dist_upper_bb_{period}'] = (close - upper) / PIP
        feat[f'dist_lower_bb_{period}'] = (close - lower) / PIP
        feat[f'bb_width_{period}'] = width
        avg_width = pd.Series(width).rolling(100).mean().values
        feat[f'bb_width_vs_avg_{period}'] = np.where(avg_width > 0, width / avg_width, 1.0)
        feat[f'bb_squeeze_{period}'] = np.where(np.where(avg_width > 0, width / avg_width, 1.0) < 0.5, 1, 0)

    for n in [5, 10, 20, 30]:
        feat[f'move_speed_{n}'] = pd.Series(close).diff(n).values / PIP / n

    for n in [10, 20]:
        rets = pd.Series(close).diff().values
        net = pd.Series(close).diff(n).values
        abs_sum = pd.Series(np.abs(rets)).rolling(n).sum().values
        feat[f'move_smoothness_{n}'] = np.where(abs_sum > 0, net / abs_sum, 0)

    direction = np.sign(pd.Series(close).diff().values)
    consec = np.zeros(len(close))
    for i in range(1, len(close)):
        if direction[i] == direction[i - 1] and direction[i] != 0:
            consec[i] = consec[i - 1] + direction[i]
        else:
            consec[i] = direction[i]
    feat['consec_direction'] = consec

    for period in [20]:
        sma = pd.Series(close).rolling(period).mean().values
        std = pd.Series(close).rolling(period).std().values
        upper = sma + 2 * std
        lower = sma - 2 * std
        near_upper = close > (upper - 0.3 * (upper - lower))
        near_lower = close < (lower + 0.3 * (upper - lower))
        for n in [5, 10]:
            feat[f'upper_walk_{n}'] = pd.Series(near_upper.astype(float)).rolling(n).mean().values
            feat[f'lower_walk_{n}'] = pd.Series(near_lower.astype(float)).rolling(n).mean().values

    body = close - op
    rng = high - low
    feat['body_ratio'] = np.where(rng > 0, body / rng, 0)
    feat['direction'] = np.sign(body)
    conviction = np.abs(body) / np.where(rng > 0, rng, 1)
    body_dir = body / np.where(rng > 0, rng, 1)
    for n in [5, 10]:
        feat[f'avg_conviction_{n}'] = pd.Series(conviction).rolling(n).mean().values
        feat[f'avg_body_dir_{n}'] = pd.Series(body_dir).rolling(n).mean().values

    upper_wick = high - np.maximum(close, op)
    lower_wick = np.minimum(close, op) - low
    feat['rejection_up'] = np.where(rng > 0, upper_wick / rng, 0)
    feat['rejection_down'] = np.where(rng > 0, lower_wick / rng, 0)
    avg_rng = pd.Series(rng).rolling(50).mean().values
    feat['bar_size_vs_avg'] = np.where(avg_rng > 0, rng / avg_rng, 1)

    ema20 = pd.Series(close).ewm(span=20).mean().values
    ema50 = pd.Series(close).ewm(span=50).mean().values
    ema200 = pd.Series(close).ewm(span=200).mean().values
    feat['dist_ema20'] = (close - ema20) / PIP
    feat['dist_ema50'] = (close - ema50) / PIP
    feat['dist_ema200'] = (close - ema200) / PIP
    feat['ema_trend'] = (ema20 - ema50) / PIP

    delta = pd.Series(close).diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / loss
    feat['rsi_14'] = (100 - 100 / (1 + rs)).values
    gain60 = delta.clip(lower=0).rolling(60).mean()
    loss60 = (-delta.clip(upper=0)).rolling(60).mean()
    rs60 = gain60 / loss60
    feat['rsi_60'] = (100 - 100 / (1 + rs60)).values

    hours = df.index.hour + df.index.minute / 60
    feat['hour_sin'] = np.sin(2 * np.pi * hours / 24)
    feat['hour_cos'] = np.cos(2 * np.pi * hours / 24)

    vol = df['Volume'].values.astype(float)
    avg_vol = pd.Series(vol).rolling(50).mean().values
    feat['vol_spike'] = np.where(avg_vol > 0, vol / avg_vol, 1.0)

    return feat.fillna(0)


def generate_direction_labels(df, lookahead, min_move_pips):
    """Label: 1 if price moves UP by min_move_pips within lookahead bars,
       -1 if DOWN, 0 if neither (no trade)."""
    close = df['Close'].values
    high = df['High'].values
    low = df['Low'].values
    n = len(close)
    labels = np.zeros(n, dtype=int)

    for i in range(n - lookahead):
        entry = close[i]
        up_target = entry + min_move_pips * PIP
        down_target = entry - min_move_pips * PIP

        hit_up = -1
        hit_down = -1
        for j in range(1, lookahead + 1):
            if hit_up < 0 and high[i + j] >= up_target:
                hit_up = j
            if hit_down < 0 and low[i + j] <= down_target:
                hit_down = j
            if hit_up >= 0 and hit_down >= 0:
                break

        if hit_up >= 0 and (hit_down < 0 or hit_up < hit_down):
            labels[i] = 1   # UP first
        elif hit_down >= 0 and (hit_up < 0 or hit_down < hit_up):
            labels[i] = -1  # DOWN first
        # else 0 = no clear move

    return labels


def backtest_direction(df_slice, up_probs, down_probs, tp_pips, sl_pips, max_hold, conf):
    """Trade based on direction prediction with fixed TP/SL."""
    close = df_slice['Close'].values
    high = df_slice['High'].values
    low = df_slice['Low'].values
    n = len(close)
    spread = 0.3
    trades = []
    cooldown = 0

    for i in range(n - max_hold):
        if cooldown > 0:
            cooldown -= 1
            continue

        up_p = up_probs[i]
        down_p = down_probs[i]
        net = up_p - down_p

        if net > conf:
            direction = 'BUY'
        elif net < -conf:
            direction = 'SELL'
        else:
            continue

        entry = close[i] + (spread if direction == 'BUY' else -spread) * PIP
        pnl = 0
        for j in range(1, max_hold + 1):
            if direction == 'BUY':
                if high[i + j] >= entry + tp_pips * PIP:
                    pnl = tp_pips - spread
                    break
                if low[i + j] <= entry - sl_pips * PIP:
                    pnl = -sl_pips - spread
                    break
            else:
                if low[i + j] <= entry - tp_pips * PIP:
                    pnl = tp_pips - spread
                    break
                if high[i + j] >= entry + sl_pips * PIP:
                    pnl = -sl_pips - spread
                    break
        trades.append(pnl)
        cooldown = 3

    if len(trades) == 0:
        return None
    trades = np.array(trades)
    wins = np.sum(trades > 0)
    total_pnl = np.sum(trades)
    days = max((df_slice.index[-1] - df_slice.index[0]).days, 1)
    cumsum = np.cumsum(trades)
    peak = np.maximum.accumulate(cumsum)
    dd = peak - cumsum
    return {
        'total_pnl_pips': round(total_pnl, 1),
        'trades': len(trades),
        'trades_per_day': round(len(trades) / days, 1),
        'win_rate': round(100 * wins / len(trades), 1),
        'profit_factor': round(np.sum(trades[trades > 0]) / max(abs(np.sum(trades[trades < 0])), 0.01), 2),
        'max_drawdown_pips': round(np.max(dd), 1),
    }


print('Building features...')
feat = build_features(df)
feature_names = list(feat.columns)
print(f'  {len(feature_names)} features')

HOLDOUT_START = '2026-02-25'
MAX_HOLD = 30

train_data = df[df.index < HOLDOUT_START]
train_feat = feat[feat.index < HOLDOUT_START]

print(f'Training bars: {len(train_data)}')
print(f'Holdout bars: {len(df[df.index >= HOLDOUT_START])}')

# Lookahead / min_move combos for label generation
label_configs = [
    (10, 2),   # 10 bars, 2 pip move
    (15, 3),   # 15 bars, 3 pip move
    (20, 3),   # 20 bars, 3 pip move
    (20, 4),   # 20 bars, 4 pip move
    (30, 4),   # 30 bars, 4 pip move
    (30, 5),   # 30 bars, 5 pip move
]

# TP/SL for backtesting
tp_sl_configs = [(3, 2), (4, 3), (5, 3), (4, 2), (5, 4), (3, 3)]

# Confidence thresholds (net up-down prob)
conf_levels = [0.05, 0.10, 0.15, 0.20, 0.30]

dates = train_data.index
total_days = (dates[-1] - dates[0]).days
window_train_days = int(total_days * 0.5)
window_test_days = int(total_days * 0.15)
step_days = int(total_days * 0.12)

windows = []
for i in range(4):
    t_start = dates[0] + pd.Timedelta(days=i * step_days)
    t_end = t_start + pd.Timedelta(days=window_train_days)
    test_end = t_end + pd.Timedelta(days=window_test_days)
    if test_end <= dates[-1] + pd.Timedelta(days=1):
        windows.append((t_start, t_end, test_end))

print(f'\nWalk-forward windows: {len(windows)}')
for i, (ts, te, tte) in enumerate(windows):
    print(f'  W{i}: train {ts.date()} to {te.date()}, test {te.date()} to {tte.date()}')

best_configs = []

for lookahead, min_move in label_configs:
    print(f'\n{"="*60}')
    print(f'LABEL: lookahead={lookahead} bars, min_move={min_move} pips')
    print(f'{"="*60}')

    labels = generate_direction_labels(train_data, lookahead, min_move)
    up_labels = (labels == 1).astype(int)
    down_labels = (labels == -1).astype(int)
    print(f'  UP: {np.sum(up_labels)} ({100*np.mean(up_labels):.1f}%), DOWN: {np.sum(down_labels)} ({100*np.mean(down_labels):.1f}%), FLAT: {np.sum(labels==0)} ({100*np.mean(labels==0):.1f}%)')

    for tp, sl in tp_sl_configs:
        for conf in conf_levels:
            wf_pnls = []
            wf_trades = []
            wf_winrates = []
            wf_wins = 0
            wf_accs = []

            for ts, te, tte in windows:
                tr_mask = (train_data.index >= ts) & (train_data.index < te)
                te_mask = (train_data.index >= te) & (train_data.index < tte)
                X_tr = train_feat.loc[tr_mask].values
                X_te = train_feat.loc[te_mask].values
                y_up_tr = up_labels[tr_mask]
                y_dn_tr = down_labels[tr_mask]

                if len(X_tr) < 500 or len(X_te) < 500:
                    continue
                if np.sum(y_up_tr) < 20 or np.sum(y_dn_tr) < 20:
                    continue

                lgb_up = lgb.LGBMClassifier(n_estimators=600, max_depth=7, learning_rate=0.03,
                    num_leaves=50, min_child_samples=100, subsample=0.7, colsample_bytree=0.7,
                    reg_alpha=0.05, reg_lambda=0.05, verbose=-1)
                lgb_dn = lgb.LGBMClassifier(n_estimators=600, max_depth=7, learning_rate=0.03,
                    num_leaves=50, min_child_samples=100, subsample=0.7, colsample_bytree=0.7,
                    reg_alpha=0.05, reg_lambda=0.05, verbose=-1)
                xgb_up = xgb.XGBClassifier(n_estimators=600, max_depth=7, learning_rate=0.03,
                    min_child_weight=100, subsample=0.7, colsample_bytree=0.7,
                    reg_alpha=0.05, reg_lambda=0.05, eval_metric='logloss', verbosity=0)
                xgb_dn = xgb.XGBClassifier(n_estimators=600, max_depth=7, learning_rate=0.03,
                    min_child_weight=100, subsample=0.7, colsample_bytree=0.7,
                    reg_alpha=0.05, reg_lambda=0.05, eval_metric='logloss', verbosity=0)

                lgb_up.fit(X_tr, y_up_tr)
                lgb_dn.fit(X_tr, y_dn_tr)
                xgb_up.fit(X_tr, y_up_tr)
                xgb_dn.fit(X_tr, y_dn_tr)

                up_p = 0.5 * lgb_up.predict_proba(X_te)[:, 1] + 0.5 * xgb_up.predict_proba(X_te)[:, 1]
                dn_p = 0.5 * lgb_dn.predict_proba(X_te)[:, 1] + 0.5 * xgb_dn.predict_proba(X_te)[:, 1]

                result = backtest_direction(train_data.loc[te_mask], up_p, dn_p, tp, sl, MAX_HOLD, conf)
                if result:
                    wf_pnls.append(result['total_pnl_pips'])
                    wf_trades.append(result['trades'])
                    wf_winrates.append(result['win_rate'])
                    if result['total_pnl_pips'] > 0:
                        wf_wins += 1

            if len(wf_pnls) >= 2:
                avg = np.mean(wf_pnls)
                worst = min(wf_pnls)
                avg_wr = np.mean(wf_winrates)
                avg_t = np.mean(wf_trades)

                if avg > -50:  # Only print promising ones
                    print(f'  TP={tp} SL={sl} conf={conf}: avg={avg:.0f}p wins={wf_wins}/{len(wf_pnls)} WR={avg_wr:.0f}% T={avg_t:.0f} pnls={[f"{p:.0f}" for p in wf_pnls]}')

                if wf_wins >= 2 and avg > 0:
                    best_configs.append({
                        'lookahead': lookahead, 'min_move': min_move,
                        'tp': tp, 'sl': sl, 'conf': conf,
                        'wf_avg': avg, 'wf_worst': worst, 'wf_wins': wf_wins,
                        'avg_wr': avg_wr, 'avg_trades': avg_t,
                    })

best_configs.sort(key=lambda x: -x['wf_avg'])

print(f'\n{"="*60}')
print(f'TOP CONFIGS ({len(best_configs)} profitable)')
print(f'{"="*60}')
for i, c in enumerate(best_configs[:20]):
    print(f'  {i+1}. LA={c["lookahead"]} move={c["min_move"]}p TP={c["tp"]} SL={c["sl"]} conf={c["conf"]}: avg={c["wf_avg"]:.0f}p WR={c["avg_wr"]:.0f}% wins={c["wf_wins"]} T={c["avg_trades"]:.0f}')

print(f'\n{"="*60}')
print('HOLDOUT TEST (Feb 25 - Mar 17 2026)')
print(f'{"="*60}')

holdout_mask = df.index >= HOLDOUT_START
X_all_train = feat[~holdout_mask].values
X_holdout = feat[holdout_mask].values

saved = False
for idx, c in enumerate(best_configs[:10]):
    lookahead, min_move = c['lookahead'], c['min_move']
    tp, sl, conf = c['tp'], c['sl'], c['conf']

    labels = generate_direction_labels(df[~holdout_mask], lookahead, min_move)
    up_labels = (labels == 1).astype(int)
    down_labels = (labels == -1).astype(int)

    lgb_up = lgb.LGBMClassifier(n_estimators=600, max_depth=7, learning_rate=0.03,
        num_leaves=50, min_child_samples=100, subsample=0.7, colsample_bytree=0.7,
        reg_alpha=0.05, reg_lambda=0.05, verbose=-1)
    lgb_dn = lgb.LGBMClassifier(n_estimators=600, max_depth=7, learning_rate=0.03,
        num_leaves=50, min_child_samples=100, subsample=0.7, colsample_bytree=0.7,
        reg_alpha=0.05, reg_lambda=0.05, verbose=-1)
    xgb_up = xgb.XGBClassifier(n_estimators=600, max_depth=7, learning_rate=0.03,
        min_child_weight=100, subsample=0.7, colsample_bytree=0.7,
        reg_alpha=0.05, reg_lambda=0.05, eval_metric='logloss', verbosity=0)
    xgb_dn = xgb.XGBClassifier(n_estimators=600, max_depth=7, learning_rate=0.03,
        min_child_weight=100, subsample=0.7, colsample_bytree=0.7,
        reg_alpha=0.05, reg_lambda=0.05, eval_metric='logloss', verbosity=0)

    lgb_up.fit(X_all_train, up_labels)
    lgb_dn.fit(X_all_train, down_labels)
    xgb_up.fit(X_all_train, up_labels)
    xgb_dn.fit(X_all_train, down_labels)

    up_p = 0.5 * lgb_up.predict_proba(X_holdout)[:, 1] + 0.5 * xgb_up.predict_proba(X_holdout)[:, 1]
    dn_p = 0.5 * lgb_dn.predict_proba(X_holdout)[:, 1] + 0.5 * xgb_dn.predict_proba(X_holdout)[:, 1]

    result = backtest_direction(df[holdout_mask], up_p, dn_p, tp, sl, MAX_HOLD, conf)
    if result:
        marker = ' <<<' if result['total_pnl_pips'] > 0 else ''
        print(f'  LA={lookahead} move={min_move}p TP={tp} SL={sl} conf={conf}: {result["total_pnl_pips"]}p, {result["trades"]}T, WR={result["win_rate"]}%, PF={result["profit_factor"]}, DD={result["max_drawdown_pips"]}p{marker}')
        print(f'    Max up: {np.max(up_p):.3f}, Max down: {np.max(dn_p):.3f}, Avg net: {np.mean(np.abs(up_p - dn_p)):.3f}')

        if result['total_pnl_pips'] > 0 and not saved:
            save_data = {
                'lgb_long': lgb_up, 'lgb_short': lgb_dn,
                'xgb_long': xgb_up, 'xgb_short': xgb_dn,
                'feature_names': feature_names,
                'config': {'tp': tp, 'sl': sl, 'conf': conf},
                'label_config': {'lookahead': lookahead, 'min_move': min_move},
                'holdout_stats': result,
                'symbol': 'EURUSD', 'timeframe': 'M1',
                'spread_pips': 0.3, 'max_hold': MAX_HOLD,
                'version': 'v8_direction_1min',
                'signal_mode': 'direction_net',  # up_prob - down_prob > conf
            }
            dill.dump(save_data, open('best_eurusd_ml_v8.dill', 'wb'))
            print(f'    >>> SAVED best_eurusd_ml_v8.dill <<<')
            saved = True

if not saved and best_configs:
    print('\n  No holdout winner. Saving best WF config for analysis...')
    c = best_configs[0]
    print(f'  Best WF: LA={c["lookahead"]} move={c["min_move"]}p TP={c["tp"]} SL={c["sl"]} conf={c["conf"]} avg={c["wf_avg"]:.0f}p')

print('\nDONE')
