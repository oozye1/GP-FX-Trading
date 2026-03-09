"""
GP-FX-Trading — Fast GPU-friendly training
============================================
Uses pure numpy vectorised evaluation instead of bar-by-bar backtesting.
Signal → position → returns → Sharpe, all computed as array operations.

~0.05s per evaluation instead of ~4 minutes.
"""

import math, operator, random, time
from pathlib import Path
from typing import Tuple, List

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
ARG_NAMES  = [f"{p}_{f}" for p in PAIRS for f in ("Open", "High", "Low", "Close")]
DATA_DIR   = Path(".")

TRAIN_START, TRAIN_END = "2022-07-05", "2024-01-01"
VAL_START,   VAL_END   = "2024-01-02", "2024-07-04"
TEST_START,  TEST_END  = "2024-07-05", "2025-07-05"

POP_SIZE   = 500
N_GEN      = 25
P_CX       = 0.90
P_MUT      = 0.15
MAX_DEPTH  = 6
MAX_LEN    = 40
ELITISM    = 10
PARSIMONY  = 0.005
DEAD_BAND  = 0.10  # 10% change required to trade (as fraction)
COMMISSION = 0.00003  # round-trip commission estimate

# ─────────────────────────────────────────────────────────────────────────────
# 1. Data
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

def load_all(folder=DATA_DIR):
    dfs = []
    for p in PAIRS:
        f = folder / f"{p}_Candlestick_5_M_BID_05.07.2022-05.07.2025.csv"
        if not f.exists(): raise FileNotFoundError(f)
        dfs.append(load_pair(p, f))
    return pd.concat(dfs, axis=1).dropna()

def split(df):
    return (df.loc[TRAIN_START:TRAIN_END],
            df.loc[VAL_START:VAL_END],
            df.loc[TEST_START:TEST_END])

# ─────────────────────────────────────────────────────────────────────────────
# 2. GP Primitives (numpy vectorised)
# ─────────────────────────────────────────────────────────────────────────────
def pdiv(a, b):
    return np.divide(a, b, out=np.copy(a).astype(float), where=np.abs(b) > 1e-8)

def gt(a, b):
    return np.where(a > b, 100.0, -100.0)

def ite(c, a, b):
    return np.where(c > 0, a, b)

pset = gp.PrimitiveSet("FX", 16, prefix="inp")
pset.addPrimitive(np.add, 2)
pset.addPrimitive(np.subtract, 2)
pset.addPrimitive(np.multiply, 2)
pset.addPrimitive(pdiv, 2, name="pdiv")
pset.addPrimitive(np.sin, 1, name="sin")
pset.addPrimitive(np.cos, 1, name="cos")
pset.addPrimitive(np.tanh, 1, name="tanh")
pset.addPrimitive(gt, 2, name="gt")
pset.addPrimitive(np.maximum, 2, name="max2")
pset.addPrimitive(np.minimum, 2, name="min2")
pset.addPrimitive(np.negative, 1, name="neg")
pset.addPrimitive(np.abs, 1, name="abs")
pset.addPrimitive(ite, 3, name="ite")
pset.addEphemeralConstant("rand", lambda: random.uniform(-1.0, 1.0))

for i, n in enumerate(ARG_NAMES):
    pset.renameArguments(**{f"inp{i}": n})

creator.create("FitnessMin", base.Fitness, weights=(-1.0,))
creator.create("Individual", gp.PrimitiveTree, fitness=creator.FitnessMin)

toolbox = base.Toolbox()
toolbox.register("expr", gp.genHalfAndHalf, pset=pset, min_=1, max_=MAX_DEPTH)
toolbox.register("individual", tools.initIterate, creator.Individual, toolbox.expr)
toolbox.register("population", tools.initRepeat, list, toolbox.individual)
toolbox.register("compile", gp.compile, pset=pset)
toolbox.register("select", tools.selTournament, tournsize=3)
toolbox.register("mate", gp.cxOnePoint)
toolbox.register("expr_mut", gp.genFull, min_=0, max_=2)
toolbox.register("mutate", gp.mutUniform, expr=toolbox.expr_mut, pset=pset)
toolbox.decorate("mate", gp.staticLimit(key=len, max_value=MAX_LEN))
toolbox.decorate("mutate", gp.staticLimit(key=len, max_value=MAX_LEN))

# ─────────────────────────────────────────────────────────────────────────────
# 3. FAST vectorised fitness (no bar-by-bar simulation)
# ─────────────────────────────────────────────────────────────────────────────
PENALTY = 1e6

def fast_evaluate(individual, input_arrays, close_prices, close_returns):
    """
    Evaluate fitness using pure numpy — no backtesting loop.

    1. Run GP tree on all bars at once → desired exposure array
    2. Apply dead-band filter
    3. Compute strategy returns = position * market_returns - commission * |position_change|
    4. Compute Sharpe ratio from strategy returns
    """
    try:
        func = toolbox.compile(expr=individual)

        # 1) GP signal → desired exposure (clip to [-1, 1])
        raw_signal = func(*input_arrays)
        if np.isscalar(raw_signal):
            return (PENALTY,)
        raw_signal = np.where(np.isfinite(raw_signal), raw_signal, 0.0)
        exposure = np.clip(raw_signal / 100.0, -1.0, 1.0)

        # 2) Dead-band: only change position if signal moves > DEAD_BAND
        position = np.empty_like(exposure)
        position[0] = 0.0
        for i in range(1, len(exposure)):
            if abs(exposure[i] - position[i-1]) > DEAD_BAND:
                position[i] = exposure[i]
            else:
                position[i] = position[i-1]

        # 3) Strategy returns: position[t-1] * return[t] - commission * |trade|
        trades = np.abs(np.diff(position, prepend=0.0))
        strat_returns = position[:-1] * close_returns - COMMISSION * trades[:-1]

        # 4) Sharpe ratio (annualised, 5-min bars)
        # ~75,000 bars/year for 24/5 forex
        bars_per_year = 365.25 * 24 * 12  # 5-min bars
        mean_ret = np.mean(strat_returns)
        std_ret = np.std(strat_returns)

        if std_ret < 1e-10 or np.isnan(mean_ret):
            return (PENALTY,)

        sharpe = (mean_ret / std_ret) * np.sqrt(bars_per_year)
        total_return = np.sum(strat_returns)
        n_trades = np.sum(trades > 0.001)

        if n_trades < 10 or np.isnan(sharpe):
            return (PENALTY,)

        # Fitness: exp(-sharpe) + parsimony
        fitness = math.exp(-sharpe) + PARSIMONY * len(individual)
        return (fitness,)

    except Exception:
        return (PENALTY,)

# ─────────────────────────────────────────────────────────────────────────────
# 4. Pre-compute arrays for a data slice
# ─────────────────────────────────────────────────────────────────────────────
def precompute(df_slice):
    """Return (input_arrays, close_prices, close_returns) for fast_evaluate."""
    input_arrays = [df_slice[c].to_numpy(dtype=np.float64) for c in ARG_NAMES]
    close = df_slice["USDJPY_Close"].to_numpy(dtype=np.float64)
    returns = np.diff(close) / close[:-1]
    return input_arrays, close, returns

# ─────────────────────────────────────────────────────────────────────────────
# 5. Evolution
# ─────────────────────────────────────────────────────────────────────────────
def run_evolution(train_inputs, train_close, train_returns):
    def _eval(ind):
        return fast_evaluate(ind, train_inputs, train_close, train_returns)

    pop = toolbox.population(n=POP_SIZE)
    hof = tools.HallOfFame(10, similar=lambda a, b: a == b)

    stats = tools.Statistics(lambda ind: ind.fitness.values[0])
    stats.register("min", np.min)
    stats.register("avg", np.mean)

    t0 = time.time()

    # Evaluate initial population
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
        print(f"Gen {gen:02d}/{N_GEN} | best={rec['min']:.4f} | "
              f"avg={rec['avg']:.2f} | {time.time()-g0:.1f}s (ETA {eta:.0f}s)",
              flush=True)

    return hof

# ─────────────────────────────────────────────────────────────────────────────
# 6. Detailed backtest for reporting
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

    trades = np.abs(np.diff(position, prepend=0.0))
    strat_returns = position[:-1] * returns - COMMISSION * trades[:-1]

    cum_returns = np.cumprod(1 + strat_returns)
    total_return = (cum_returns[-1] - 1) * 100

    bars_per_year = 365.25 * 24 * 12
    mean_r = np.mean(strat_returns)
    std_r = np.std(strat_returns)
    sharpe = (mean_r / std_r) * np.sqrt(bars_per_year) if std_r > 1e-10 else 0

    # Max drawdown
    peak = np.maximum.accumulate(cum_returns)
    dd = (cum_returns - peak) / peak
    max_dd = np.min(dd) * 100

    n_trades = int(np.sum(trades > 0.001))

    # Win rate on trades
    trade_indices = np.where(trades[:-1] > 0.001)[0]
    if len(trade_indices) > 1:
        trade_rets = []
        for i in range(len(trade_indices) - 1):
            start, end = trade_indices[i], trade_indices[i+1]
            trade_rets.append(np.sum(strat_returns[start:end]))
        win_rate = np.mean([1 for r in trade_rets if r > 0]) / len(trade_rets) * 100 if trade_rets else 0
    else:
        win_rate = 0

    print(f"\n=== {label} ===", flush=True)
    print(f"  Return:    {total_return:.2f}%", flush=True)
    print(f"  Sharpe:    {sharpe:.3f}", flush=True)
    print(f"  Max DD:    {max_dd:.2f}%", flush=True)
    print(f"  Trades:    {n_trades}", flush=True)
    print(f"  Win Rate:  {win_rate:.1f}%", flush=True)
    print(f"  Tree Size: {len(individual)} nodes", flush=True)

    return {
        "return": total_return, "sharpe": sharpe, "max_dd": max_dd,
        "trades": n_trades, "win_rate": win_rate,
    }

# ─────────────────────────────────────────────────────────────────────────────
# 7. Main
# ─────────────────────────────────────────────────────────────────────────────
def main():
    print("GP-FX-Trading — Fast Training", flush=True)
    print(f"Pop={POP_SIZE}, Gen={N_GEN}, Depth={MAX_DEPTH}, Nodes={MAX_LEN}, "
          f"Parsimony={PARSIMONY}, DeadBand={DEAD_BAND}", flush=True)

    print("\nLoading data...", flush=True)
    df = load_all()
    train, val, test = split(df)
    print(f"Train: {len(train)} | Val: {len(val)} | Test: {len(test)}", flush=True)

    # Pre-compute numpy arrays
    train_in, train_close, train_ret = precompute(train)
    val_in, val_close, val_ret = precompute(val)
    test_in, test_close, test_ret = precompute(test)

    # Benchmark
    pop_test = toolbox.population(n=1)
    t0 = time.time()
    for _ in range(100):
        fast_evaluate(pop_test[0], train_in, train_close, train_ret)
    per_eval = (time.time() - t0) / 100
    total_evals = POP_SIZE + int(POP_SIZE * 0.9 * N_GEN)
    est_min = total_evals * per_eval / 60
    print(f"\nBenchmark: {per_eval*1000:.1f}ms/eval | "
          f"~{total_evals} evals | ETA: {est_min:.0f} min\n", flush=True)

    # Evolve
    hof = run_evolution(train_in, train_close, train_ret)

    # Validate
    print("\nValidating...", flush=True)
    scores = [fast_evaluate(ind, val_in, val_close, val_ret)[0] for ind in hof]
    best_idx = int(np.argmin(scores))
    best = hof[best_idx]
    print(f"Best on validation: HoF #{best_idx+1}, fitness={scores[best_idx]:.4f}", flush=True)

    # Test
    detailed_backtest(best, test_in, test_close, test_ret, "TEST (out-of-sample)")

    # Also show training performance for comparison
    detailed_backtest(best, train_in, train_close, train_ret, "TRAIN (in-sample)")

    # Save
    with open("best_individual.dill", "wb") as f:
        dill.dump(best, f)
    print("\nSaved best_individual.dill", flush=True)

if __name__ == "__main__":
    main()
