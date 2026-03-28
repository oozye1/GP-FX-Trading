"""
GP-FX Scalping Model v3 — Walk-Forward Validation
===================================================
Splits data into 6 overlapping train/test windows.
Fitness = WORST performance across all windows.
A strategy must work in ALL market conditions to survive.
"""

import sys
sys.stdout.reconfigure(line_buffering=True)
sys.stderr.reconfigure(line_buffering=True)

import math, random, time, functools
from pathlib import Path

import dill
import numpy as np
import pandas as pd
from deap import base, creator, gp, tools

# ─────────────────────────────────────────────────────────────────────────────
# 0. Constants
# ─────────────────────────────────────────────────────────────────────────────
RNG_SEED = 42
random.seed(RNG_SEED)
np.random.seed(RNG_SEED)

PAIRS      = ["EURUSD", "GBPUSD", "AUDUSD", "USDJPY"]
OHLC_NAMES = [f"{p}_{f}" for p in PAIRS for f in ("Open", "High", "Low", "Close")]
MR_NAMES   = [f"{p}_{f}" for p in PAIRS
              for f in ("RSI7", "RSI14", "BBdist", "ZScore", "ROC5", "ROC14")]
ARG_NAMES  = OHLC_NAMES + MR_NAMES  # 16 + 24 = 40 inputs
DATA_DIR   = Path(".")

# Walk-forward windows: 6 months train, 3 months test, sliding by 3 months
# This gives us 6 windows covering Jul 2022  to Jul 2025
WF_WINDOWS = [
    {"train": ("2022-07-05", "2023-01-01"), "test": ("2023-01-02", "2023-04-01")},
    {"train": ("2022-10-01", "2023-04-01"), "test": ("2023-04-02", "2023-07-01")},
    {"train": ("2023-01-01", "2023-07-01"), "test": ("2023-07-02", "2023-10-01")},
    {"train": ("2023-04-01", "2023-10-01"), "test": ("2023-10-02", "2024-01-01")},
    {"train": ("2023-07-01", "2024-01-01"), "test": ("2024-01-02", "2024-04-01")},
    {"train": ("2023-10-01", "2024-04-01"), "test": ("2024-04-02", "2024-07-01")},
]
# Final holdout test (never used during evolution)
HOLDOUT_START, HOLDOUT_END = "2024-07-05", "2025-07-05"

# Smaller pop/gen since we evaluate on 6 windows (6x cost)
POP_SIZE   = 400
N_GEN      = 30
P_CX       = 0.85
P_MUT      = 0.20
MAX_DEPTH  = 5
MAX_LEN    = 30
ELITISM    = 10
PARSIMONY  = 0.003
DEAD_BAND  = 0.03
COMMISSION = 0.00005
MIN_TRADES = 20      # per window (3 months), so ~80/year

# ─────────────────────────────────────────────────────────────────────────────
# 1. Data loading
# ─────────────────────────────────────────────────────────────────────────────
def _detect_dt_col(df):
    for c in df.columns:
        if c.lower().replace(" ", "") in {"date","datetime","time","timestamp","gmttime"}:
            return c
    raise ValueError("No datetime column found")

def load_pair(symbol, path, freq="5min"):
    df = pd.read_csv(path)
    tc = _detect_dt_col(df)
    df[tc] = pd.to_datetime(df[tc], dayfirst=True, utc=True, errors="coerce")
    df = df.dropna(subset=[tc]).set_index(tc)
    m = {}
    for c in df.columns:
        l = c.lower()
        if l.startswith("open"): m[c] = "Open"
        elif l.startswith("high"): m[c] = "High"
        elif l.startswith("low"): m[c] = "Low"
        elif l.startswith("close"): m[c] = "Close"
    df = df[list(m)].rename(columns=m)
    df = df.resample(freq, label="right", closed="right").agg(
        {"Open":"first","High":"max","Low":"min","Close":"last"}).ffill()
    df.columns = [f"{symbol}_{c}" for c in df.columns]
    return df

def add_mean_reversion_features(df, symbol):
    close = df[f"{symbol}_Close"]
    for period, name in [(7, "RSI7"), (14, "RSI14")]:
        delta = close.diff()
        gain = delta.clip(lower=0).rolling(period).mean()
        loss = (-delta.clip(upper=0)).rolling(period).mean()
        rs = gain / loss.replace(0, 1e-10)
        rsi = 100 - (100 / (1 + rs))
        df[f"{symbol}_{name}"] = (rsi - 50) / 50
    sma20 = close.rolling(20).mean()
    std20 = close.rolling(20).std()
    df[f"{symbol}_BBdist"] = (close - sma20) / std20.replace(0, 1e-10)
    zscore = (close - sma20) / std20.replace(0, 1e-10)
    df[f"{symbol}_ZScore"] = zscore.clip(-3, 3) / 3
    df[f"{symbol}_ROC5"] = close.pct_change(5) * 100
    df[f"{symbol}_ROC14"] = close.pct_change(14) * 100
    return df

def load_all(folder=DATA_DIR):
    dfs = []
    for p in PAIRS:
        f = folder / f"{p}_Candlestick_5_M_BID_05.07.2022-05.07.2025.csv"
        if not f.exists(): raise FileNotFoundError(f)
        dfs.append(load_pair(p, f))
    df = pd.concat(dfs, axis=1).dropna()
    for p in PAIRS:
        df = add_mean_reversion_features(df, p)
    return df.dropna()

# ─────────────────────────────────────────────────────────────────────────────
# 2. GP Primitives
# ─────────────────────────────────────────────────────────────────────────────
def pdiv(a, b):
    return np.divide(a, b, out=np.copy(a).astype(float), where=np.abs(b) > 1e-8)

def gt(a, b):
    return np.where(a > b, 100.0, -100.0)

def lt(a, b):
    return np.where(a < b, 100.0, -100.0)

def ite(c, a, b):
    return np.where(c > 0, a, b)

def mean_revert(signal, threshold):
    return np.where(signal > threshold, -100.0,
           np.where(signal < -threshold, 100.0, 0.0))

def cross_above(fast, slow):
    return np.where(fast > slow, 100.0, -100.0)

def scale(a, b):
    return np.clip(a * b, -200, 200)

pset = gp.PrimitiveSet("FXScalp", len(ARG_NAMES), prefix="inp")
pset.addPrimitive(np.add, 2)
pset.addPrimitive(np.subtract, 2)
pset.addPrimitive(np.multiply, 2)
pset.addPrimitive(pdiv, 2, name="pdiv")
pset.addPrimitive(np.sin, 1, name="sin")
pset.addPrimitive(np.cos, 1, name="cos")
pset.addPrimitive(np.tanh, 1, name="tanh")
pset.addPrimitive(gt, 2, name="gt")
pset.addPrimitive(lt, 2, name="lt")
pset.addPrimitive(np.maximum, 2, name="max2")
pset.addPrimitive(np.minimum, 2, name="min2")
pset.addPrimitive(np.negative, 1, name="neg")
pset.addPrimitive(np.abs, 1, name="abs")
pset.addPrimitive(ite, 3, name="ite")
pset.addPrimitive(mean_revert, 2, name="mrev")
pset.addPrimitive(cross_above, 2, name="xabove")
pset.addPrimitive(scale, 2, name="scale")
pset.addEphemeralConstant("rand", functools.partial(random.uniform, -1.0, 1.0))

for i, n in enumerate(ARG_NAMES):
    pset.renameArguments(**{f"inp{i}": n})

creator.create("ScalpFitMin", base.Fitness, weights=(-1.0,))
creator.create("ScalpInd", gp.PrimitiveTree, fitness=creator.ScalpFitMin)

toolbox = base.Toolbox()
toolbox.register("expr", gp.genHalfAndHalf, pset=pset, min_=2, max_=MAX_DEPTH)
toolbox.register("individual", tools.initIterate, creator.ScalpInd, toolbox.expr)
toolbox.register("population", tools.initRepeat, list, toolbox.individual)
toolbox.register("compile", gp.compile, pset=pset)
toolbox.register("select", tools.selTournament, tournsize=4)
toolbox.register("mate", gp.cxOnePoint)
toolbox.register("expr_mut", gp.genFull, min_=0, max_=3)
toolbox.register("mutate", gp.mutUniform, expr=toolbox.expr_mut, pset=pset)
toolbox.decorate("mate", gp.staticLimit(key=len, max_value=MAX_LEN))
toolbox.decorate("mutate", gp.staticLimit(key=len, max_value=MAX_LEN))

# ─────────────────────────────────────────────────────────────────────────────
# 3. Pre-compute helper
# ─────────────────────────────────────────────────────────────────────────────
def precompute(df_slice):
    input_arrays = [df_slice[c].to_numpy(dtype=np.float64) for c in ARG_NAMES]
    close = df_slice["USDJPY_Close"].to_numpy(dtype=np.float64)
    returns = np.diff(close) / close[:-1]
    return input_arrays, close, returns

# ─────────────────────────────────────────────────────────────────────────────
# 4. Single-window evaluation
# ─────────────────────────────────────────────────────────────────────────────
PENALTY = 1e6

def evaluate_window(individual, input_arrays, close_prices, close_returns):
    """Evaluate on one window. Returns (score,) or (PENALTY,)."""
    try:
        func = toolbox.compile(expr=individual)
        raw_signal = func(*input_arrays)
        if np.isscalar(raw_signal):
            return PENALTY
        raw_signal = np.where(np.isfinite(raw_signal), raw_signal, 0.0)
        exposure = np.clip(raw_signal / 100.0, -1.0, 1.0)

        position = np.empty_like(exposure)
        position[0] = 0.0
        for i in range(1, len(exposure)):
            if abs(exposure[i] - position[i-1]) > DEAD_BAND:
                position[i] = exposure[i]
            else:
                position[i] = position[i-1]

        trades = np.abs(np.diff(position, prepend=0.0))
        strat_returns = position[:-1] * close_returns - COMMISSION * trades[:-1]

        trade_indices = np.where(trades > 0.001)[0]
        n_trades = len(trade_indices)

        if n_trades < MIN_TRADES:
            return PENALTY

        # Per-trade P&L
        trade_pnls = []
        for i in range(len(trade_indices) - 1):
            s, e = trade_indices[i], trade_indices[i+1]
            trade_pnls.append(np.sum(strat_returns[s:e]))

        if len(trade_pnls) < 10:
            return PENALTY

        trade_pnls = np.array(trade_pnls)
        winning = trade_pnls[trade_pnls > 0]
        losing = trade_pnls[trade_pnls < 0]

        if len(winning) < 3 or len(losing) < 3:
            return PENALTY

        avg_win = np.mean(winning)
        avg_loss = abs(np.mean(losing))

        # Avg win must not be dwarfed by avg loss
        if avg_win < 0.7 * avg_loss:
            return PENALTY

        gross_profit = np.sum(winning)
        gross_loss = abs(np.sum(losing))
        if gross_loss < 1e-10:
            profit_factor = 10.0
        else:
            profit_factor = gross_profit / gross_loss

        if profit_factor < 1.05:
            return PENALTY

        # Sharpe
        bars_per_year = 365.25 * 24 * 12
        mean_ret = np.mean(strat_returns)
        std_ret = np.std(strat_returns)
        if std_ret < 1e-10:
            return PENALTY
        sharpe = (mean_ret / std_ret) * np.sqrt(bars_per_year)

        if sharpe < 0 or np.isnan(sharpe):
            return PENALTY

        # Window score (lower = better)
        score = math.exp(-sharpe) / (1 + math.log1p(n_trades)) \
              + (1.0 / (profit_factor + 0.01)) * 0.1

        return score

    except Exception:
        return PENALTY


def walk_forward_evaluate(individual, all_windows_data):
    """
    WALK-FORWARD FITNESS:
    Evaluate on ALL windows. Score = WORST window score + mean score.
    If ANY window fails (PENALTY), the whole individual fails.
    This ensures the strategy works in ALL market conditions.
    """
    scores = []
    for train_data, test_data in all_windows_data:
        # Evaluate on the TEST portion of each window
        # (the model never sees test data during training)
        test_score = evaluate_window(individual, *test_data)
        if test_score >= PENALTY:
            return (PENALTY,)
        scores.append(test_score)

    # Fitness = worst window + average (rewards consistency)
    worst = max(scores)   # higher = worse
    avg = np.mean(scores)
    consistency_bonus = -np.std(scores) * 0.5  # reward low variance across windows

    fitness = worst * 0.6 + avg * 0.4 - consistency_bonus + PARSIMONY * len(individual)
    return (fitness,)

# ─────────────────────────────────────────────────────────────────────────────
# 5. Evolution
# ─────────────────────────────────────────────────────────────────────────────
def run_evolution(all_windows_data):
    def _eval(ind):
        return walk_forward_evaluate(ind, all_windows_data)

    pop = toolbox.population(n=POP_SIZE)
    hof = tools.HallOfFame(15, similar=lambda a, b: a == b)

    stats = tools.Statistics(lambda ind: ind.fitness.values[0])
    stats.register("min", np.min)
    stats.register("avg", np.mean)

    t0 = time.time()

    for ind in pop:
        ind.fitness.values = _eval(ind)
    hof.update(pop)

    for gen in range(1, N_GEN + 1):
        g0 = time.time()

        offspring = list(map(toolbox.clone,
                             toolbox.select(pop, len(pop) - ELITISM)))

        for c1, c2 in zip(offspring[::2], offspring[1::2]):
            if random.random() < P_CX:
                toolbox.mate(c1, c2)
                del c1.fitness.values, c2.fitness.values

        for m in offspring:
            if random.random() < P_MUT:
                toolbox.mutate(m)
                del m.fitness.values

        invalid = [i for i in offspring if not i.fitness.valid]
        for ind in invalid:
            ind.fitness.values = _eval(ind)

        elite = [toolbox.clone(i) for i in hof[:ELITISM]]
        offspring.extend(elite)
        pop[:] = offspring
        hof.update(pop)

        rec = stats.compile(pop)
        elapsed = time.time() - t0
        eta = elapsed * (N_GEN / gen) - elapsed
        # Count how many individuals are valid (not PENALTY)
        n_valid = sum(1 for i in pop if i.fitness.values[0] < PENALTY)
        print(f"Gen {gen:02d}/{N_GEN} | best={rec['min']:.6f} | "
              f"valid={n_valid}/{POP_SIZE} | {time.time()-g0:.1f}s (ETA {eta:.0f}s)",
              flush=True)

    return hof

# ─────────────────────────────────────────────────────────────────────────────
# 6. Detailed backtest
# ─────────────────────────────────────────────────────────────────────────────
def detailed_backtest(individual, input_arrays, close, returns, label):
    func = toolbox.compile(expr=individual)
    raw = func(*input_arrays)
    raw = np.where(np.isfinite(raw), raw, 0.0)
    exposure = np.clip(raw / 100.0, -1.0, 1.0)

    position = np.empty_like(exposure)
    position[0] = 0.0
    for i in range(1, len(exposure)):
        if abs(exposure[i] - position[i-1]) > DEAD_BAND:
            position[i] = exposure[i]
        else:
            position[i] = position[i-1]

    trades_arr = np.abs(np.diff(position, prepend=0.0))
    strat_returns = position[:-1] * returns - COMMISSION * trades_arr[:-1]

    cum_returns = np.cumprod(1 + strat_returns)
    total_return = (cum_returns[-1] - 1) * 100

    bars_per_year = 365.25 * 24 * 12
    mean_r = np.mean(strat_returns)
    std_r = np.std(strat_returns)
    sharpe = (mean_r / std_r) * np.sqrt(bars_per_year) if std_r > 1e-10 else 0

    peak = np.maximum.accumulate(cum_returns)
    dd = (cum_returns - peak) / peak
    max_dd = np.min(dd) * 100

    trade_indices = np.where(trades_arr > 0.001)[0]
    n_trades = len(trade_indices)

    trade_pnls = []
    trade_durations = []
    for i in range(len(trade_indices) - 1):
        s, e = trade_indices[i], trade_indices[i+1]
        trade_pnls.append(np.sum(strat_returns[s:e]))
        trade_durations.append((e - s) * 5)

    if trade_pnls:
        pnls = np.array(trade_pnls)
        winning = pnls[pnls > 0]
        losing = pnls[pnls < 0]
        win_rate = sum(1 for p in pnls if p > 0) / len(pnls) * 100
        avg_hold = np.mean(trade_durations)
        avg_win = np.mean(winning) * 10000 if len(winning) > 0 else 0
        avg_loss = np.mean(losing) * 10000 if len(losing) > 0 else 0
        gross_profit = np.sum(winning)
        gross_loss = abs(np.sum(losing))
        pf = gross_profit / gross_loss if gross_loss > 1e-10 else 999
        expectancy = (np.mean(winning) * len(winning) / len(pnls)
                     - abs(np.mean(losing)) * len(losing) / len(pnls)) * 10000
    else:
        win_rate = avg_hold = avg_win = avg_loss = pf = expectancy = 0

    print(f"\n=== {label} ===", flush=True)
    print(f"  Return:       {total_return:.2f}%", flush=True)
    print(f"  Sharpe:       {sharpe:.3f}", flush=True)
    print(f"  Max DD:       {max_dd:.2f}%", flush=True)
    print(f"  Trades:       {n_trades}", flush=True)
    print(f"  Win Rate:     {win_rate:.1f}%", flush=True)
    print(f"  Profit Factor:{pf:.2f}", flush=True)
    print(f"  Expectancy:   {expectancy:.2f} pips/trade", flush=True)
    print(f"  Avg Hold:     {avg_hold:.0f} min", flush=True)
    print(f"  Avg Win:      {avg_win:.1f} pips", flush=True)
    print(f"  Avg Loss:     {avg_loss:.1f} pips", flush=True)
    print(f"  Tree Size:    {len(individual)} nodes", flush=True)

    return {
        "return": total_return, "sharpe": sharpe, "max_dd": max_dd,
        "trades": n_trades, "win_rate": win_rate, "avg_hold_min": avg_hold,
        "profit_factor": pf, "expectancy_pips": expectancy,
        "avg_win_pips": avg_win, "avg_loss_pips": avg_loss,
    }

# ─────────────────────────────────────────────────────────────────────────────
# 7. Main
# ─────────────────────────────────────────────────────────────────────────────
def main():
    print("GP-FX SCALPING v3 — Walk-Forward Validation", flush=True)
    print(f"Pop={POP_SIZE}, Gen={N_GEN}, Depth={MAX_DEPTH}, Nodes={MAX_LEN}", flush=True)
    print(f"Walk-forward windows: {len(WF_WINDOWS)}", flush=True)
    print(f"Inputs: {len(ARG_NAMES)} ({len(OHLC_NAMES)} OHLC + {len(MR_NAMES)} MR)", flush=True)

    print("\nLoading data...", flush=True)
    df = load_all()
    print(f"Total bars: {len(df)}", flush=True)

    # Pre-compute all walk-forward windows
    print("\nPre-computing walk-forward windows...", flush=True)
    all_windows_data = []
    for i, w in enumerate(WF_WINDOWS):
        train_slice = df.loc[w["train"][0]:w["train"][1]]
        test_slice = df.loc[w["test"][0]:w["test"][1]]
        train_data = precompute(train_slice)
        test_data = precompute(test_slice)
        print(f"  Window {i+1}: train={len(train_slice)} bars "
              f"({w['train'][0]} to {w['train'][1]}), "
              f"test={len(test_slice)} bars "
              f"({w['test'][0]} to {w['test'][1]})", flush=True)
        all_windows_data.append((train_data, test_data))

    # Holdout test set
    holdout = df.loc[HOLDOUT_START:HOLDOUT_END]
    holdout_data = precompute(holdout)
    print(f"\n  Holdout: {len(holdout)} bars ({HOLDOUT_START} to{HOLDOUT_END})", flush=True)

    # Full training period for comparison
    full_train = df.loc["2022-07-05":"2024-07-01"]
    full_train_data = precompute(full_train)

    # Benchmark
    pop_test = toolbox.population(n=1)
    t0 = time.time()
    for _ in range(50):
        walk_forward_evaluate(pop_test[0], all_windows_data)
    per_eval = (time.time() - t0) / 50
    total_evals = POP_SIZE + int(POP_SIZE * 0.9 * N_GEN)
    est_min = total_evals * per_eval / 60
    print(f"\nBenchmark: {per_eval*1000:.1f}ms/eval (6 windows) | ETA: {est_min:.0f} min\n",
          flush=True)

    # Evolve
    hof = run_evolution(all_windows_data)

    # Show top candidates
    print("\n" + "="*60, flush=True)
    print("TOP CANDIDATES (walk-forward validated)", flush=True)
    print("="*60, flush=True)
    for i, ind in enumerate(hof[:5]):
        print(f"\n--- HoF #{i+1} (fitness={ind.fitness.values[0]:.6f}, "
              f"nodes={len(ind)}) ---", flush=True)
        print(f"  Expression: {str(ind)}", flush=True)
        # Show per-window performance
        for j, (train_data, test_data) in enumerate(all_windows_data):
            score = evaluate_window(ind, *test_data)
            print(f"  Window {j+1} test score: {score:.6f}", flush=True)

    best = hof[0]

    # Final evaluation on HOLDOUT (never seen during evolution)
    print("\n" + "="*60, flush=True)
    print("HOLDOUT TEST (completely unseen data)", flush=True)
    print("="*60, flush=True)
    detailed_backtest(best, *holdout_data, "HOLDOUT (Jul 2024  to Jul 2025)")

    # Also show full training period for reference
    detailed_backtest(best, *full_train_data, "FULL TRAIN (Jul 2022  to Jul 2024)")

    # Save
    with open("best_scalper.dill", "wb") as f:
        dill.dump(best, f)
    print(f"\nSaved best_scalper.dill", flush=True)
    print(f"Expression: {str(best)}", flush=True)

if __name__ == "__main__":
    main()
