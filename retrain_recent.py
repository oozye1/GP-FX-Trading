"""Retrain v6 BB context model on recent MT5 data (Jul 2025 - Mar 2026)"""
import sys
sys.stdout.reconfigure(line_buffering=True)

import pandas as pd, numpy as np, dill, warnings
import lightgbm as lgb, xgboost as xgb
warnings.filterwarnings('ignore')

PIP = 0.0001

print('Loading recent MT5 data...')
df = pd.read_csv('EURUSD_5min_recent.csv', index_col='time', parse_dates=True)
print(f'Bars: {len(df)}, Range: {df.index[0].date()} to {df.index[-1].date()}')


def build_features(df):
    feat = pd.DataFrame(index=df.index)
    close = df['Close'].values
    high = df['High'].values
    low = df['Low'].values
    op = df['Open'].values

    for period in [20, 30]:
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
        feat[f'bb_width_roc_{period}'] = pd.Series(width).pct_change(5).values * 100
        avg_width = pd.Series(width).rolling(50).mean().values
        feat[f'bb_width_vs_avg_{period}'] = np.where(avg_width > 0, width / avg_width, 1.0)
        feat[f'bb_squeeze_{period}'] = np.where(np.where(avg_width > 0, width / avg_width, 1.0) < 0.5, 1, 0)

    for n in [3, 6, 12]:
        feat[f'move_speed_{n}'] = pd.Series(close).diff(n).values / PIP / n
    for n in [6, 12]:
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
        for n in [4, 8]:
            feat[f'upper_walk_{n}'] = pd.Series(near_upper.astype(float)).rolling(n).mean().values
            feat[f'lower_walk_{n}'] = pd.Series(near_lower.astype(float)).rolling(n).mean().values

    body = close - op
    rng = high - low
    feat['body_ratio'] = np.where(rng > 0, body / rng, 0)
    feat['direction'] = np.sign(body)
    conviction = np.abs(body) / np.where(rng > 0, rng, 1)
    body_dir = body / np.where(rng > 0, rng, 1)
    for n in [3, 6]:
        feat[f'avg_conviction_{n}'] = pd.Series(conviction).rolling(n).mean().values
        feat[f'avg_body_dir_{n}'] = pd.Series(body_dir).rolling(n).mean().values

    upper_wick = high - np.maximum(close, op)
    lower_wick = np.minimum(close, op) - low
    feat['rejection_up'] = np.where(rng > 0, upper_wick / rng, 0)
    feat['rejection_down'] = np.where(rng > 0, lower_wick / rng, 0)
    avg_rng = pd.Series(rng).rolling(20).mean().values
    feat['bar_size_vs_avg'] = np.where(avg_rng > 0, rng / avg_rng, 1)

    ema20 = pd.Series(close).ewm(span=20).mean().values
    ema50 = pd.Series(close).ewm(span=50).mean().values
    feat['dist_ema20'] = (close - ema20) / PIP
    feat['dist_ema50'] = (close - ema50) / PIP
    feat['ema_trend'] = (ema20 - ema50) / PIP

    delta = pd.Series(close).diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / loss
    feat['rsi_14'] = (100 - 100 / (1 + rs)).values

    hours = df.index.hour + df.index.minute / 60
    feat['hour_sin'] = np.sin(2 * np.pi * hours / 24)
    feat['hour_cos'] = np.cos(2 * np.pi * hours / 24)

    return feat.fillna(0)


def generate_labels(df, tp_pips, sl_pips, max_hold):
    close = df['Close'].values
    high = df['High'].values
    low = df['Low'].values
    n = len(close)
    label_long = np.zeros(n, dtype=int)
    label_short = np.zeros(n, dtype=int)
    spread = 0.5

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
    spread = 0.5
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
        cooldown = 2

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

HOLDOUT_START = '2026-01-10'

print('\n============================================================')
print('WALK-FORWARD TRAINING (recent data)')
print('============================================================')

train_data = df[df.index < HOLDOUT_START]
train_feat = feat[feat.index < HOLDOUT_START]
print(f'Training bars: {len(train_data)}')
print(f'Holdout bars: {len(df[df.index >= HOLDOUT_START])}')

configs = [(3, 3), (4, 3), (5, 3), (6, 3), (7, 4), (5, 4), (6, 4), (8, 5), (6, 5), (10, 5)]
conf_levels = [0.35, 0.40, 0.45, 0.50, 0.55]

dates = train_data.index
total_days = (dates[-1] - dates[0]).days
window_train_days = int(total_days * 0.5)
window_test_days = int(total_days * 0.15)
step_days = int(total_days * 0.15)

windows = []
for i in range(3):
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
    label_long, label_short = generate_labels(train_data, tp, sl, 24)

    for conf in conf_levels:
        wf_pnls = []
        wf_wins = 0

        for ts, te, tte in windows:
            tr_mask = (train_data.index >= ts) & (train_data.index < te)
            te_mask = (train_data.index >= te) & (train_data.index < tte)
            X_tr = train_feat.loc[tr_mask].values
            X_te = train_feat.loc[te_mask].values
            y_l_tr = label_long[tr_mask]
            y_s_tr = label_short[tr_mask]

            if len(X_tr) < 100 or len(X_te) < 100:
                continue
            if np.sum(y_l_tr) < 10 or np.sum(y_s_tr) < 10:
                continue

            lgb_l = lgb.LGBMClassifier(n_estimators=800, max_depth=8, learning_rate=0.03,
                num_leaves=63, min_child_samples=50, subsample=0.7, colsample_bytree=0.7, reg_alpha=0.01, reg_lambda=0.01, verbose=-1)
            lgb_s = lgb.LGBMClassifier(n_estimators=800, max_depth=8, learning_rate=0.03,
                num_leaves=63, min_child_samples=50, subsample=0.7, colsample_bytree=0.7, reg_alpha=0.01, reg_lambda=0.01, verbose=-1)
            xgb_l = xgb.XGBClassifier(n_estimators=800, max_depth=8, learning_rate=0.03,
                min_child_weight=50, subsample=0.7, colsample_bytree=0.7, reg_alpha=0.01, reg_lambda=0.01,
                eval_metric='logloss', verbosity=0)
            xgb_s = xgb.XGBClassifier(n_estimators=800, max_depth=8, learning_rate=0.03,
                min_child_weight=50, subsample=0.7, colsample_bytree=0.7, reg_alpha=0.01, reg_lambda=0.01,
                eval_metric='logloss', verbosity=0)

            lgb_l.fit(X_tr, y_l_tr)
            lgb_s.fit(X_tr, y_s_tr)
            xgb_l.fit(X_tr, y_l_tr)
            xgb_s.fit(X_tr, y_s_tr)

            lp = 0.5 * lgb_l.predict_proba(X_te)[:, 1] + 0.5 * xgb_l.predict_proba(X_te)[:, 1]
            sp = 0.5 * lgb_s.predict_proba(X_te)[:, 1] + 0.5 * xgb_s.predict_proba(X_te)[:, 1]

            result = backtest_predictions(train_data.loc[te_mask], lp, sp, tp, sl, 24, conf)
            if result and result['total_pnl_pips'] > 0:
                wf_pnls.append(result['total_pnl_pips'])
                wf_wins += 1
            elif result:
                wf_pnls.append(result['total_pnl_pips'])

        if len(wf_pnls) >= 2:
            avg = np.mean(wf_pnls)
            worst = min(wf_pnls)
            consistency = max(wf_pnls) - min(wf_pnls)
            print(f'  conf={conf}: WF avg={avg:.0f}p, wins={wf_wins}/{len(wf_pnls)}, worst={worst:.0f}p, spread={consistency:.0f}p, pnls={[f"{p:.0f}" for p in wf_pnls]}')

            if wf_wins >= 2 and avg > 0:
                best_configs.append({
                    'tp': tp, 'sl': sl, 'conf': conf,
                    'wf_avg': avg, 'wf_worst': worst, 'consistency': consistency,
                })

best_configs.sort(key=lambda x: x['consistency'])

print('\n============================================================')
print('TOP 10 MOST CONSISTENT CONFIGS')
print('============================================================')
for i, c in enumerate(best_configs[:10]):
    print(f'  {i+1}. TP={c["tp"]} SL={c["sl"]} conf={c["conf"]}: avg={c["wf_avg"]:.0f}p, worst={c["wf_worst"]:.0f}p, spread={c["consistency"]:.0f}p')

print('\n============================================================')
print('HOLDOUT TEST (Jan-Mar 2026) - COMPLETELY UNSEEN')
print('============================================================')

holdout_mask = df.index >= HOLDOUT_START
X_all_train = feat[~holdout_mask].values
X_holdout = feat[holdout_mask].values

for idx, c in enumerate(best_configs[:8]):
    tp, sl, conf = c['tp'], c['sl'], c['conf']
    label_long, label_short = generate_labels(df[~holdout_mask], tp, sl, 24)

    lgb_l = lgb.LGBMClassifier(n_estimators=500, max_depth=6, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, reg_alpha=0.1, reg_lambda=0.1, verbose=-1)
    lgb_s = lgb.LGBMClassifier(n_estimators=500, max_depth=6, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, reg_alpha=0.1, reg_lambda=0.1, verbose=-1)
    xgb_l = xgb.XGBClassifier(n_estimators=500, max_depth=6, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, reg_alpha=0.1, reg_lambda=0.1,
        eval_metric='logloss', verbosity=0)
    xgb_s = xgb.XGBClassifier(n_estimators=500, max_depth=6, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, reg_alpha=0.1, reg_lambda=0.1,
        eval_metric='logloss', verbosity=0)

    lgb_l.fit(X_all_train, label_long)
    lgb_s.fit(X_all_train, label_short)
    xgb_l.fit(X_all_train, label_long)
    xgb_s.fit(X_all_train, label_short)

    lp = 0.5 * lgb_l.predict_proba(X_holdout)[:, 1] + 0.5 * xgb_l.predict_proba(X_holdout)[:, 1]
    sp = 0.5 * lgb_s.predict_proba(X_holdout)[:, 1] + 0.5 * xgb_s.predict_proba(X_holdout)[:, 1]

    result = backtest_predictions(df[holdout_mask], lp, sp, tp, sl, 24, conf)
    if result:
        print(f'  TP={tp} SL={sl} conf={conf}: {result["total_pnl_pips"]}p, T/day={result["trades_per_day"]}, WR={result["win_rate"]}%, PF={result["profit_factor"]}, DD={result["max_drawdown_pips"]}p')

        # Check confidence distribution
        print(f'    Long > 0.6: {np.sum(lp > 0.6)}, > 0.55: {np.sum(lp > 0.55)}, > 0.5: {np.sum(lp > 0.5)}')
        print(f'    Short > 0.6: {np.sum(sp > 0.6)}, > 0.55: {np.sum(sp > 0.55)}, > 0.5: {np.sum(sp > 0.5)}')
        print(f'    Max long: {np.max(lp):.3f}, Max short: {np.max(sp):.3f}')

        if idx == 0:
            save_data = {
                'lgb_long': lgb_l, 'lgb_short': lgb_s,
                'xgb_long': xgb_l, 'xgb_short': xgb_s,
                'feature_names': feature_names,
                'config': {'tp': tp, 'sl': sl, 'conf': conf},
                'holdout_stats': result,
                'symbol': 'EURUSD', 'timeframe': 'M5',
                'spread_pips': 0.5, 'max_hold': 24,
                'version': 'v6_recent_retrain',
            }
            dill.dump(save_data, open('best_eurusd_ml_v6_recent.dill', 'wb'))
            print(f'    SAVED best_eurusd_ml_v6_recent.dill')

print('\nDONE')
