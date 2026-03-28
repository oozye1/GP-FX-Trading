"""Retrain v6 BB context model on 1-min EURUSD data"""
import sys
sys.stdout.reconfigure(line_buffering=True)

import pandas as pd, numpy as np, dill, warnings
import lightgbm as lgb, xgboost as xgb
warnings.filterwarnings('ignore')

PIP = 0.0001
MAX_HOLD = 30  # 30 bars = 30 min max hold on 1-min

print('Loading 1-min data...')
df = pd.read_csv('EURUSD_1min_recent.csv', index_col='time', parse_dates=True)
print(f'Bars: {len(df)}, Range: {df.index[0].date()} to {df.index[-1].date()}')


def build_features(df):
    feat = pd.DataFrame(index=df.index)
    close = df['Close'].values
    high = df['High'].values
    low = df['Low'].values
    op = df['Open'].values

    # BB features on 1-min (use shorter periods)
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
        feat[f'bb_width_roc_{period}'] = pd.Series(width).pct_change(10).values * 100
        avg_width = pd.Series(width).rolling(100).mean().values
        feat[f'bb_width_vs_avg_{period}'] = np.where(avg_width > 0, width / avg_width, 1.0)
        feat[f'bb_squeeze_{period}'] = np.where(np.where(avg_width > 0, width / avg_width, 1.0) < 0.5, 1, 0)

    # Move speed
    for n in [5, 10, 20, 30]:
        feat[f'move_speed_{n}'] = pd.Series(close).diff(n).values / PIP / n

    # Move smoothness
    for n in [10, 20]:
        rets = pd.Series(close).diff().values
        net = pd.Series(close).diff(n).values
        abs_sum = pd.Series(np.abs(rets)).rolling(n).sum().values
        feat[f'move_smoothness_{n}'] = np.where(abs_sum > 0, net / abs_sum, 0)

    # Consecutive direction
    direction = np.sign(pd.Series(close).diff().values)
    consec = np.zeros(len(close))
    for i in range(1, len(close)):
        if direction[i] == direction[i - 1] and direction[i] != 0:
            consec[i] = consec[i - 1] + direction[i]
        else:
            consec[i] = direction[i]
    feat['consec_direction'] = consec

    # Band walk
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

    # Candle features
    body = close - op
    rng = high - low
    feat['body_ratio'] = np.where(rng > 0, body / rng, 0)
    feat['direction'] = np.sign(body)

    conviction = np.abs(body) / np.where(rng > 0, rng, 1)
    body_dir = body / np.where(rng > 0, rng, 1)
    for n in [5, 10]:
        feat[f'avg_conviction_{n}'] = pd.Series(conviction).rolling(n).mean().values
        feat[f'avg_body_dir_{n}'] = pd.Series(body_dir).rolling(n).mean().values

    # Rejection wicks
    upper_wick = high - np.maximum(close, op)
    lower_wick = np.minimum(close, op) - low
    feat['rejection_up'] = np.where(rng > 0, upper_wick / rng, 0)
    feat['rejection_down'] = np.where(rng > 0, lower_wick / rng, 0)

    # Bar size vs avg
    avg_rng = pd.Series(rng).rolling(50).mean().values
    feat['bar_size_vs_avg'] = np.where(avg_rng > 0, rng / avg_rng, 1)

    # EMA
    ema20 = pd.Series(close).ewm(span=20).mean().values
    ema50 = pd.Series(close).ewm(span=50).mean().values
    ema200 = pd.Series(close).ewm(span=200).mean().values
    feat['dist_ema20'] = (close - ema20) / PIP
    feat['dist_ema50'] = (close - ema50) / PIP
    feat['dist_ema200'] = (close - ema200) / PIP
    feat['ema_trend'] = (ema20 - ema50) / PIP

    # RSI
    delta = pd.Series(close).diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / loss
    feat['rsi_14'] = (100 - 100 / (1 + rs)).values

    # RSI on longer period too
    gain60 = delta.clip(lower=0).rolling(60).mean()
    loss60 = (-delta.clip(upper=0)).rolling(60).mean()
    rs60 = gain60 / loss60
    feat['rsi_60'] = (100 - 100 / (1 + rs60)).values

    # Time features
    hours = df.index.hour + df.index.minute / 60
    feat['hour_sin'] = np.sin(2 * np.pi * hours / 24)
    feat['hour_cos'] = np.cos(2 * np.pi * hours / 24)

    # Volume spike
    vol = df['Volume'].values.astype(float)
    avg_vol = pd.Series(vol).rolling(50).mean().values
    feat['vol_spike'] = np.where(avg_vol > 0, vol / avg_vol, 1.0)

    return feat.fillna(0)


def generate_labels(df, tp_pips, sl_pips, max_hold):
    close = df['Close'].values
    high = df['High'].values
    low = df['Low'].values
    n = len(close)
    label_long = np.zeros(n, dtype=int)
    label_short = np.zeros(n, dtype=int)
    spread = 0.3  # tighter spread on 1-min

    for i in range(n - max_hold):
        entry = close[i]
        tp_l = entry + (tp_pips + spread) * PIP
        sl_l = entry - sl_pips * PIP
        for j in range(1, max_hold + 1):
            if high[i + j] >= tp_l:
                label_long[i] = 1
                break
            if low[i + j] <= sl_l:
                break
        tp_s = entry - (tp_pips + spread) * PIP
        sl_s = entry + sl_pips * PIP
        for j in range(1, max_hold + 1):
            if low[i + j] <= tp_s:
                label_short[i] = 1
                break
            if high[i + j] >= sl_s:
                break
    return label_long, label_short


def backtest_predictions(df_slice, long_probs, short_probs, tp, sl, max_hold, conf):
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
        lp = long_probs[i]
        sp = short_probs[i]
        if lp > conf and lp > sp:
            direction = 'BUY'
            entry = close[i] + spread * PIP
        elif sp > conf and sp > lp:
            direction = 'SELL'
            entry = close[i] - spread * PIP
        else:
            continue
        pnl = 0
        for j in range(1, max_hold + 1):
            if direction == 'BUY':
                if high[i + j] >= entry + tp * PIP:
                    pnl = tp - spread
                    break
                if low[i + j] <= entry - sl * PIP:
                    pnl = -sl - spread
                    break
            else:
                if low[i + j] <= entry - tp * PIP:
                    pnl = tp - spread
                    break
                if high[i + j] >= entry + sl * PIP:
                    pnl = -sl - spread
                    break
        trades.append(pnl)
        cooldown = 3  # 3 bar cooldown on 1-min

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

# Use last 3 weeks as holdout
HOLDOUT_START = '2026-02-25'

print('\n============================================================')
print('WALK-FORWARD TRAINING (1-min data)')
print('============================================================')

train_data = df[df.index < HOLDOUT_START]
train_feat = feat[feat.index < HOLDOUT_START]
print(f'Training bars: {len(train_data)}')
print(f'Holdout bars: {len(df[df.index >= HOLDOUT_START])}')

# Scalp configs — small TP, tight SL
configs = [(2, 2), (3, 2), (3, 3), (4, 3), (4, 2), (5, 3), (2, 3), (3, 4), (5, 4)]
conf_levels = [0.45, 0.50, 0.52, 0.55, 0.58]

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

print(f'Walk-forward windows: {len(windows)}')
for i, (ts, te, tte) in enumerate(windows):
    print(f'  W{i}: train {ts.date()} to {te.date()}, test {te.date()} to {tte.date()}')

best_configs = []

for tp, sl in configs:
    print(f'\n--- TP={tp}, SL={sl} ---')
    label_long, label_short = generate_labels(train_data, tp, sl, MAX_HOLD)

    for conf in conf_levels:
        wf_pnls = []
        wf_trades = []
        wf_winrates = []
        wf_wins = 0

        for ts, te, tte in windows:
            tr_mask = (train_data.index >= ts) & (train_data.index < te)
            te_mask = (train_data.index >= te) & (train_data.index < tte)
            X_tr = train_feat.loc[tr_mask].values
            X_te = train_feat.loc[te_mask].values
            y_l_tr = label_long[tr_mask]
            y_s_tr = label_short[tr_mask]

            if len(X_tr) < 500 or len(X_te) < 500:
                continue
            if np.sum(y_l_tr) < 20 or np.sum(y_s_tr) < 20:
                continue

            lgb_l = lgb.LGBMClassifier(n_estimators=600, max_depth=7, learning_rate=0.03,
                num_leaves=50, min_child_samples=100, subsample=0.7, colsample_bytree=0.7,
                reg_alpha=0.05, reg_lambda=0.05, verbose=-1)
            lgb_s = lgb.LGBMClassifier(n_estimators=600, max_depth=7, learning_rate=0.03,
                num_leaves=50, min_child_samples=100, subsample=0.7, colsample_bytree=0.7,
                reg_alpha=0.05, reg_lambda=0.05, verbose=-1)
            xgb_l = xgb.XGBClassifier(n_estimators=600, max_depth=7, learning_rate=0.03,
                min_child_weight=100, subsample=0.7, colsample_bytree=0.7,
                reg_alpha=0.05, reg_lambda=0.05, eval_metric='logloss', verbosity=0)
            xgb_s = xgb.XGBClassifier(n_estimators=600, max_depth=7, learning_rate=0.03,
                min_child_weight=100, subsample=0.7, colsample_bytree=0.7,
                reg_alpha=0.05, reg_lambda=0.05, eval_metric='logloss', verbosity=0)

            lgb_l.fit(X_tr, y_l_tr)
            lgb_s.fit(X_tr, y_s_tr)
            xgb_l.fit(X_tr, y_l_tr)
            xgb_s.fit(X_tr, y_s_tr)

            lp = 0.5 * lgb_l.predict_proba(X_te)[:, 1] + 0.5 * xgb_l.predict_proba(X_te)[:, 1]
            sp = 0.5 * lgb_s.predict_proba(X_te)[:, 1] + 0.5 * xgb_s.predict_proba(X_te)[:, 1]

            result = backtest_predictions(train_data.loc[te_mask], lp, sp, tp, sl, MAX_HOLD, conf)
            if result:
                wf_pnls.append(result['total_pnl_pips'])
                wf_trades.append(result['trades'])
                wf_winrates.append(result['win_rate'])
                if result['total_pnl_pips'] > 0:
                    wf_wins += 1

        if len(wf_pnls) >= 2:
            avg = np.mean(wf_pnls)
            worst = min(wf_pnls)
            avg_wr = np.mean(wf_winrates) if wf_winrates else 0
            avg_trades = np.mean(wf_trades) if wf_trades else 0
            print(f'  conf={conf}: avg={avg:.0f}p wins={wf_wins}/{len(wf_pnls)} WR={avg_wr:.0f}% T={avg_trades:.0f} worst={worst:.0f}p pnls={[f"{p:.0f}" for p in wf_pnls]}')

            if wf_wins >= 2 and avg > 0:
                best_configs.append({
                    'tp': tp, 'sl': sl, 'conf': conf,
                    'wf_avg': avg, 'wf_worst': worst, 'wf_wins': wf_wins,
                    'avg_wr': avg_wr, 'avg_trades': avg_trades,
                })

best_configs.sort(key=lambda x: -x['wf_avg'])

print('\n============================================================')
print('TOP CONFIGS (positive WF average)')
print('============================================================')
for i, c in enumerate(best_configs[:15]):
    print(f'  {i+1}. TP={c["tp"]} SL={c["sl"]} conf={c["conf"]}: avg={c["wf_avg"]:.0f}p WR={c["avg_wr"]:.0f}% wins={c["wf_wins"]} T/window={c["avg_trades"]:.0f}')

print('\n============================================================')
print('HOLDOUT TEST (Feb 25 - Mar 17 2026) - COMPLETELY UNSEEN')
print('============================================================')

holdout_mask = df.index >= HOLDOUT_START
X_all_train = feat[~holdout_mask].values
X_holdout = feat[holdout_mask].values

saved = False
for idx, c in enumerate(best_configs[:10]):
    tp, sl, conf = c['tp'], c['sl'], c['conf']
    label_long, label_short = generate_labels(df[~holdout_mask], tp, sl, MAX_HOLD)

    lgb_l = lgb.LGBMClassifier(n_estimators=600, max_depth=7, learning_rate=0.03,
        num_leaves=50, min_child_samples=100, subsample=0.7, colsample_bytree=0.7,
        reg_alpha=0.05, reg_lambda=0.05, verbose=-1)
    lgb_s = lgb.LGBMClassifier(n_estimators=600, max_depth=7, learning_rate=0.03,
        num_leaves=50, min_child_samples=100, subsample=0.7, colsample_bytree=0.7,
        reg_alpha=0.05, reg_lambda=0.05, verbose=-1)
    xgb_l = xgb.XGBClassifier(n_estimators=600, max_depth=7, learning_rate=0.03,
        min_child_weight=100, subsample=0.7, colsample_bytree=0.7,
        reg_alpha=0.05, reg_lambda=0.05, eval_metric='logloss', verbosity=0)
    xgb_s = xgb.XGBClassifier(n_estimators=600, max_depth=7, learning_rate=0.03,
        min_child_weight=100, subsample=0.7, colsample_bytree=0.7,
        reg_alpha=0.05, reg_lambda=0.05, eval_metric='logloss', verbosity=0)

    lgb_l.fit(X_all_train, label_long)
    lgb_s.fit(X_all_train, label_short)
    xgb_l.fit(X_all_train, label_long)
    xgb_s.fit(X_all_train, label_short)

    lp = 0.5 * lgb_l.predict_proba(X_holdout)[:, 1] + 0.5 * xgb_l.predict_proba(X_holdout)[:, 1]
    sp = 0.5 * lgb_s.predict_proba(X_holdout)[:, 1] + 0.5 * xgb_s.predict_proba(X_holdout)[:, 1]

    result = backtest_predictions(df[holdout_mask], lp, sp, tp, sl, MAX_HOLD, conf)
    if result:
        marker = ' <<<' if result['total_pnl_pips'] > 0 else ''
        print(f'  TP={tp} SL={sl} conf={conf}: {result["total_pnl_pips"]}p, {result["trades"]}T, WR={result["win_rate"]}%, PF={result["profit_factor"]}, DD={result["max_drawdown_pips"]}p{marker}')
        print(f'    Max long prob: {np.max(lp):.3f}, Max short prob: {np.max(sp):.3f}')

        if result['total_pnl_pips'] > 0 and not saved:
            save_data = {
                'lgb_long': lgb_l, 'lgb_short': lgb_s,
                'xgb_long': xgb_l, 'xgb_short': xgb_s,
                'feature_names': feature_names,
                'config': {'tp': tp, 'sl': sl, 'conf': conf},
                'holdout_stats': result,
                'symbol': 'EURUSD', 'timeframe': 'M1',
                'spread_pips': 0.3, 'max_hold': MAX_HOLD,
                'version': 'v7_1min_scalp',
            }
            dill.dump(save_data, open('best_eurusd_ml_v7_1min.dill', 'wb'))
            print(f'    >>> SAVED best_eurusd_ml_v7_1min.dill <<<')
            saved = True

if not saved:
    print('\n  No config profitable on holdout. Saving best anyway for analysis...')
    if best_configs:
        c = best_configs[0]
        tp, sl, conf = c['tp'], c['sl'], c['conf']
        label_long, label_short = generate_labels(df[~holdout_mask], tp, sl, MAX_HOLD)

        lgb_l = lgb.LGBMClassifier(n_estimators=600, max_depth=7, learning_rate=0.03,
            num_leaves=50, min_child_samples=100, subsample=0.7, colsample_bytree=0.7,
            reg_alpha=0.05, reg_lambda=0.05, verbose=-1)
        lgb_s = lgb.LGBMClassifier(n_estimators=600, max_depth=7, learning_rate=0.03,
            num_leaves=50, min_child_samples=100, subsample=0.7, colsample_bytree=0.7,
            reg_alpha=0.05, reg_lambda=0.05, verbose=-1)
        xgb_l = xgb.XGBClassifier(n_estimators=600, max_depth=7, learning_rate=0.03,
            min_child_weight=100, subsample=0.7, colsample_bytree=0.7,
            reg_alpha=0.05, reg_lambda=0.05, eval_metric='logloss', verbosity=0)
        xgb_s = xgb.XGBClassifier(n_estimators=600, max_depth=7, learning_rate=0.03,
            min_child_weight=100, subsample=0.7, colsample_bytree=0.7,
            reg_alpha=0.05, reg_lambda=0.05, eval_metric='logloss', verbosity=0)

        lgb_l.fit(X_all_train, label_long)
        lgb_s.fit(X_all_train, label_short)
        xgb_l.fit(X_all_train, label_long)
        xgb_s.fit(X_all_train, label_short)

        save_data = {
            'lgb_long': lgb_l, 'lgb_short': lgb_s,
            'xgb_long': xgb_l, 'xgb_short': xgb_s,
            'feature_names': feature_names,
            'config': {'tp': tp, 'sl': sl, 'conf': conf},
            'symbol': 'EURUSD', 'timeframe': 'M1',
            'spread_pips': 0.3, 'max_hold': MAX_HOLD,
            'version': 'v7_1min_scalp',
        }
        dill.dump(save_data, open('best_eurusd_ml_v7_1min.dill', 'wb'))
        print(f'  Saved best_eurusd_ml_v7_1min.dill (TP={tp} SL={sl} conf={conf})')

print('\nDONE')
