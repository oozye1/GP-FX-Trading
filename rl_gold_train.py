"""Reinforcement Learning Gold Scalper
======================================
DQN agent learns to BUY, SELL, or HOLD on XAUUSD 1-min bars.
Reward = realised PnL after spread. No labels needed — agent discovers patterns.

State: BB features, price action, momentum, time
Actions: 0=HOLD, 1=BUY, 2=SELL
"""
import sys
sys.stdout.reconfigure(line_buffering=True)

import numpy as np
import pandas as pd
import random
from collections import deque
import warnings
warnings.filterwarnings('ignore')

import MetaTrader5 as mt5
from datetime import datetime, timezone, timedelta

# ─────────────────────────────────────────────────────────────────────────────
# Download data
# ─────────────────────────────────────────────────────────────────────────────
print('Downloading XAUUSD 1-min data...')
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
    current = chunk_end
mt5.shutdown()

df = pd.concat(all_dfs, ignore_index=True)
df['time'] = pd.to_datetime(df['time'], unit='s', utc=True)
df = df.set_index('time')
df = df.rename(columns={'open': 'Open', 'high': 'High', 'low': 'Low', 'close': 'Close', 'tick_volume': 'Volume'})
df = df[~df.index.duplicated()].sort_index()
print(f'Data: {len(df)} bars, {df.index[0].date()} to {df.index[-1].date()}')


# ─────────────────────────────────────────────────────────────────────────────
# Build state features (normalised)
# ─────────────────────────────────────────────────────────────────────────────
def build_state_features(df):
    close = df['Close'].values
    high = df['High'].values
    low = df['Low'].values
    op = df['Open'].values
    vol = df['Volume'].values.astype(float)

    feat = pd.DataFrame(index=df.index)

    # BB position (0-1, already normalised)
    for period in [20, 50]:
        sma = pd.Series(close).rolling(period).mean().values
        std = pd.Series(close).rolling(period).std().values
        upper = sma + 2 * std
        lower = sma - 2 * std
        feat[f'bb_pos_{period}'] = np.where(upper != lower, (close - lower) / (upper - lower), 0.5)
        width = upper - lower
        avg_w = pd.Series(width).rolling(100).mean().values
        feat[f'bb_width_ratio_{period}'] = np.where(avg_w > 0, width / avg_w, 1.0)

    # BB offset +10 position
    sma20 = pd.Series(close).rolling(20).mean().values
    std20 = pd.Series(close).rolling(20).std().values
    upper20 = sma20 + 2 * std20
    lower20 = sma20 - 2 * std20
    off_upper = np.full(len(close), np.nan)
    off_lower = np.full(len(close), np.nan)
    off_upper[10:] = upper20[:-10]
    off_lower[10:] = lower20[:-10]
    # Normalised distance from offset bands (in terms of band width)
    off_width = off_upper - off_lower
    feat['off_bb_pos'] = np.where(off_width > 0, (close - off_lower) / off_width, 0.5)

    # Price momentum (normalised by ATR)
    atr = pd.Series(high - low).rolling(20).mean().values
    for n in [5, 10, 20]:
        move = pd.Series(close).diff(n).values
        feat[f'momentum_{n}'] = np.where(atr > 0, move / atr, 0)

    # EMA trend
    ema20 = pd.Series(close).ewm(span=20).mean().values
    ema50 = pd.Series(close).ewm(span=50).mean().values
    feat['ema_cross'] = np.where(atr > 0, (ema20 - ema50) / atr, 0)

    # EMA slope (normalised)
    ema50_slope = np.zeros(len(close))
    ema50_slope[10:] = ema50[10:] - ema50[:-10]
    feat['ema50_slope'] = np.where(atr > 0, ema50_slope / atr, 0)

    # RSI (already 0-100, normalise to -1 to 1)
    delta = pd.Series(close).diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / loss
    feat['rsi'] = ((100 - 100 / (1 + rs)).values - 50) / 50

    # Candle features
    body = close - op
    rng = high - low
    feat['body_ratio'] = np.where(rng > 0, body / rng, 0)

    # Volume spike
    avg_vol = pd.Series(vol).rolling(50).mean().values
    feat['vol_spike'] = np.clip(np.where(avg_vol > 0, vol / avg_vol, 1.0) - 1, -2, 5)

    # Consecutive direction
    direction = np.sign(pd.Series(close).diff().values)
    consec = np.zeros(len(close))
    for i in range(1, len(close)):
        if direction[i] == direction[i - 1] and direction[i] != 0:
            consec[i] = consec[i - 1] + direction[i]
        else:
            consec[i] = direction[i]
    feat['consec'] = np.clip(consec / 5, -1, 1)

    # Time features
    hours = df.index.hour + df.index.minute / 60
    feat['hour_sin'] = np.sin(2 * np.pi * hours / 24)
    feat['hour_cos'] = np.cos(2 * np.pi * hours / 24)

    return feat.fillna(0).values


print('Building features...')
features = build_state_features(df)
n_features = features.shape[1]
print(f'  {n_features} features')

close = df['Close'].values
high = df['High'].values
low = df['Low'].values


# ─────────────────────────────────────────────────────────────────────────────
# Trading environment
# ─────────────────────────────────────────────────────────────────────────────
SPREAD = 0.30
MAX_HOLD = 60
SL = 6.0

class TradingEnv:
    def __init__(self, features, close, high, low, start_idx, end_idx):
        self.features = features
        self.close = close
        self.high = high
        self.low = low
        self.start_idx = start_idx
        self.end_idx = end_idx
        self.reset()

    def reset(self):
        self.idx = self.start_idx
        self.position = 0  # 0=flat, 1=long, -1=short
        self.entry_price = 0
        self.entry_idx = 0
        self.total_pnl = 0
        self.trades = []
        self.cooldown = 0
        return self.features[self.idx]

    def step(self, action):
        """action: 0=HOLD, 1=BUY, 2=SELL"""
        reward = 0
        done = False
        info = {}

        price = self.close[self.idx]

        if self.cooldown > 0:
            self.cooldown -= 1

        if self.position != 0:
            bars_held = self.idx - self.entry_idx

            if self.position == 1:  # Long
                # Check SL
                if self.low[self.idx] <= self.entry_price - SL:
                    pnl = -SL - SPREAD
                    reward = pnl
                    self.total_pnl += pnl
                    self.trades.append(pnl)
                    self.position = 0
                    self.cooldown = 3
                    info['trade'] = f'SL_LONG pnl={pnl:.2f}'
                # Check middle BB exit (action=0 or action=2 while long)
                elif action != 1 or bars_held >= MAX_HOLD:
                    pnl = (price - self.entry_price) - SPREAD
                    reward = pnl
                    self.total_pnl += pnl
                    self.trades.append(pnl)
                    self.position = 0
                    self.cooldown = 3
                    info['trade'] = f'EXIT_LONG pnl={pnl:.2f} bars={bars_held}'

            elif self.position == -1:  # Short
                if self.high[self.idx] >= self.entry_price + SL:
                    pnl = -SL - SPREAD
                    reward = pnl
                    self.total_pnl += pnl
                    self.trades.append(pnl)
                    self.position = 0
                    self.cooldown = 3
                    info['trade'] = f'SL_SHORT pnl={pnl:.2f}'
                elif action != 2 or bars_held >= MAX_HOLD:
                    pnl = (self.entry_price - price) - SPREAD
                    reward = pnl
                    self.total_pnl += pnl
                    self.trades.append(pnl)
                    self.position = 0
                    self.cooldown = 3
                    info['trade'] = f'EXIT_SHORT pnl={pnl:.2f} bars={bars_held}'

        elif self.cooldown == 0:
            if action == 1:  # BUY
                self.position = 1
                self.entry_price = price + SPREAD
                self.entry_idx = self.idx
                reward = -0.01  # Small cost for entering
            elif action == 2:  # SELL
                self.position = -1
                self.entry_price = price - SPREAD
                self.entry_idx = self.idx
                reward = -0.01

        # Small penalty for holding to encourage action
        if self.position == 0 and action == 0:
            reward = 0

        self.idx += 1
        if self.idx >= self.end_idx:
            done = True
            # Force close any open position
            if self.position != 0:
                price = self.close[self.idx - 1]
                if self.position == 1:
                    pnl = (price - self.entry_price) - SPREAD
                else:
                    pnl = (self.entry_price - price) - SPREAD
                self.total_pnl += pnl
                self.trades.append(pnl)
                self.position = 0

        state = self.features[min(self.idx, self.end_idx - 1)]
        return state, reward, done, info


# ─────────────────────────────────────────────────────────────────────────────
# DQN Agent (simple numpy implementation — no pytorch needed)
# ─────────────────────────────────────────────────────────────────────────────
class SimpleNN:
    """2-layer neural network with numpy."""
    def __init__(self, input_dim, hidden_dim, output_dim):
        scale1 = np.sqrt(2.0 / input_dim)
        scale2 = np.sqrt(2.0 / hidden_dim)
        self.w1 = np.random.randn(input_dim, hidden_dim) * scale1
        self.b1 = np.zeros(hidden_dim)
        self.w2 = np.random.randn(hidden_dim, hidden_dim) * scale2
        self.b2 = np.zeros(hidden_dim)
        self.w3 = np.random.randn(hidden_dim, output_dim) * scale2
        self.b3 = np.zeros(output_dim)

    def forward(self, x):
        self.x = x
        self.h1 = np.maximum(0, x @ self.w1 + self.b1)  # ReLU
        self.h2 = np.maximum(0, self.h1 @ self.w2 + self.b2)
        self.out = self.h2 @ self.w3 + self.b3
        return self.out

    def predict(self, x):
        return self.forward(x)

    def copy_from(self, other):
        self.w1 = other.w1.copy()
        self.b1 = other.b1.copy()
        self.w2 = other.w2.copy()
        self.b2 = other.b2.copy()
        self.w3 = other.w3.copy()
        self.b3 = other.b3.copy()

    def update(self, x, targets, lr=0.0005):
        """Simple backprop with MSE loss."""
        batch_size = x.shape[0]

        # Forward
        h1_pre = x @ self.w1 + self.b1
        h1 = np.maximum(0, h1_pre)
        h2_pre = h1 @ self.w2 + self.b2
        h2 = np.maximum(0, h2_pre)
        out = h2 @ self.w3 + self.b3

        # Backward
        d_out = 2 * (out - targets) / batch_size

        d_w3 = h2.T @ d_out
        d_b3 = d_out.sum(axis=0)

        d_h2 = d_out @ self.w3.T
        d_h2[h2_pre <= 0] = 0

        d_w2 = h1.T @ d_h2
        d_b2 = d_h2.sum(axis=0)

        d_h1 = d_h2 @ self.w2.T
        d_h1[h1_pre <= 0] = 0

        d_w1 = x.T @ d_h1
        d_b1 = d_h1.sum(axis=0)

        # Gradient clipping
        for g in [d_w1, d_b1, d_w2, d_b2, d_w3, d_b3]:
            np.clip(g, -1.0, 1.0, out=g)

        self.w1 -= lr * d_w1
        self.b1 -= lr * d_b1
        self.w2 -= lr * d_w2
        self.b2 -= lr * d_b2
        self.w3 -= lr * d_w3
        self.b3 -= lr * d_b3

        loss = np.mean((out - targets) ** 2)
        return loss


class DQNAgent:
    def __init__(self, state_dim, n_actions=3, hidden=128):
        self.n_actions = n_actions
        self.q_net = SimpleNN(state_dim, hidden, n_actions)
        self.target_net = SimpleNN(state_dim, hidden, n_actions)
        self.target_net.copy_from(self.q_net)

        self.memory = deque(maxlen=50000)
        self.batch_size = 64
        self.gamma = 0.95
        self.epsilon = 1.0
        self.epsilon_min = 0.05
        self.epsilon_decay = 0.9995
        self.update_target_every = 500
        self.steps = 0

    def act(self, state):
        if random.random() < self.epsilon:
            return random.randint(0, self.n_actions - 1)
        q = self.q_net.predict(state.reshape(1, -1))
        return np.argmax(q[0])

    def act_greedy(self, state):
        q = self.q_net.predict(state.reshape(1, -1))
        return np.argmax(q[0])

    def remember(self, state, action, reward, next_state, done):
        self.memory.append((state, action, reward, next_state, done))

    def train_step(self):
        if len(self.memory) < self.batch_size:
            return 0

        batch = random.sample(self.memory, self.batch_size)
        states = np.array([b[0] for b in batch])
        actions = np.array([b[1] for b in batch])
        rewards = np.array([b[2] for b in batch])
        next_states = np.array([b[3] for b in batch])
        dones = np.array([b[4] for b in batch])

        # Current Q values
        current_q = self.q_net.predict(states)

        # Target Q values
        next_q = self.target_net.predict(next_states)
        max_next_q = np.max(next_q, axis=1)

        targets = current_q.copy()
        for i in range(self.batch_size):
            if dones[i]:
                targets[i, actions[i]] = rewards[i]
            else:
                targets[i, actions[i]] = rewards[i] + self.gamma * max_next_q[i]

        loss = self.q_net.update(states, targets)

        self.steps += 1
        if self.steps % self.update_target_every == 0:
            self.target_net.copy_from(self.q_net)

        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay

        return loss


# ─────────────────────────────────────────────────────────────────────────────
# Train
# ─────────────────────────────────────────────────────────────────────────────
# Split: train on first 75%, test on last 25%
split = int(len(features) * 0.75)
TRAIN_START = 200  # skip warmup
TRAIN_END = split
TEST_START = split
TEST_END = len(features) - 1

print(f'\nTrain: bars {TRAIN_START}-{TRAIN_END} ({TRAIN_END - TRAIN_START} bars)')
print(f'Test:  bars {TEST_START}-{TEST_END} ({TEST_END - TEST_START} bars)')

agent = DQNAgent(n_features, n_actions=3, hidden=128)

N_EPISODES = 30
EPISODE_LEN = 5000  # Train on random 5000-bar windows

print(f'\nTraining DQN agent: {N_EPISODES} episodes, {EPISODE_LEN} bars each')
print(f'{"="*70}')

best_test_pnl = -9999

for episode in range(N_EPISODES):
    # Random start within training data
    max_start = TRAIN_END - EPISODE_LEN - 1
    if max_start <= TRAIN_START:
        ep_start = TRAIN_START
    else:
        ep_start = random.randint(TRAIN_START, max_start)
    ep_end = min(ep_start + EPISODE_LEN, TRAIN_END)

    env = TradingEnv(features, close, high, low, ep_start, ep_end)
    state = env.reset()

    total_reward = 0
    losses = []

    while True:
        action = agent.act(state)
        next_state, reward, done, info = env.step(action)

        agent.remember(state, action, reward, next_state, done)
        loss = agent.train_step()
        if loss > 0:
            losses.append(loss)

        total_reward += reward
        state = next_state

        if done:
            break

    n_trades = len(env.trades)
    wins = sum(1 for t in env.trades if t > 0)
    wr = 100 * wins / n_trades if n_trades > 0 else 0
    avg_loss = np.mean(losses) if losses else 0

    print(f'  Ep {episode+1:3d}: PnL=${env.total_pnl:8.2f}  trades={n_trades:4d}  WR={wr:5.1f}%  eps={agent.epsilon:.3f}  loss={avg_loss:.4f}')

    # Test every 5 episodes
    if (episode + 1) % 5 == 0:
        test_env = TradingEnv(features, close, high, low, TEST_START, TEST_END)
        state = test_env.reset()
        while True:
            action = agent.act_greedy(state)
            state, _, done, _ = test_env.step(action)
            if done:
                break

        n_trades = len(test_env.trades)
        wins = sum(1 for t in test_env.trades if t > 0)
        wr = 100 * wins / n_trades if n_trades > 0 else 0
        test_days = (TEST_END - TEST_START) / (24 * 60)

        print(f'  >>> TEST: PnL=${test_env.total_pnl:8.2f}  trades={n_trades}  WR={wr:.1f}%  T/day={n_trades/test_days:.1f}')

        if test_env.total_pnl > best_test_pnl:
            best_test_pnl = test_env.total_pnl
            # Save best agent weights
            import dill
            save_data = {
                'w1': agent.q_net.w1, 'b1': agent.q_net.b1,
                'w2': agent.q_net.w2, 'b2': agent.q_net.b2,
                'w3': agent.q_net.w3, 'b3': agent.q_net.b3,
                'n_features': n_features,
                'test_pnl': test_env.total_pnl,
                'test_trades': n_trades,
                'test_wr': wr,
            }
            dill.dump(save_data, open('best_rl_gold.dill', 'wb'))
            print(f'  >>> NEW BEST — saved best_rl_gold.dill')

print(f'\n{"="*70}')
print(f'Training complete. Best test PnL: ${best_test_pnl:.2f}')

# Final test run with details
print(f'\n{"="*70}')
print(f'FINAL TEST RUN')
print(f'{"="*70}')
test_env = TradingEnv(features, close, high, low, TEST_START, TEST_END)
state = test_env.reset()
while True:
    action = agent.act_greedy(state)
    state, _, done, _ = test_env.step(action)
    if done:
        break

trades = np.array(test_env.trades)
if len(trades) > 0:
    wins = trades[trades > 0]
    losses_arr = trades[trades <= 0]
    test_days = (TEST_END - TEST_START) / (24 * 60)

    print(f'Total PnL: ${np.sum(trades):.2f}')
    print(f'Trades: {len(trades)} ({len(trades)/test_days:.1f}/day)')
    print(f'Win rate: {100*len(wins)/len(trades):.1f}%')
    print(f'Avg win: ${np.mean(wins):.2f}' if len(wins) > 0 else 'No wins')
    print(f'Avg loss: ${np.mean(losses_arr):.2f}' if len(losses_arr) > 0 else 'No losses')
    gross_w = np.sum(wins) if len(wins) > 0 else 0
    gross_l = abs(np.sum(losses_arr)) if len(losses_arr) > 0 else 0.01
    print(f'Profit factor: {gross_w/gross_l:.2f}')
    cumsum = np.cumsum(trades)
    peak = np.maximum.accumulate(cumsum)
    dd = (peak - cumsum).max()
    print(f'Max drawdown: ${dd:.2f}')
    print(f'\nAt 0.1 lot: Total=${np.sum(trades)*10:.0f}, AvgWin=${np.mean(wins)*10:.0f}, AvgLoss=${np.mean(losses_arr)*10:.0f}')
else:
    print('No trades taken')

print('\nDONE')
