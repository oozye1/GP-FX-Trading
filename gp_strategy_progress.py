"""
GP-FX-Trading — Genetic Programming USDJPY Strategy
====================================================
Evolves expression trees that output a target USDJPY exposure percentage
using cross-pair OHLC signals from EURUSD, GBPUSD, AUDUSD, USDJPY.

Improvements over original:
- Sharpe-based fitness (risk-adjusted)
- Elitism (HoF re-injected each generation)
- Parsimony pressure (penalise bloated trees)
- Expanded primitive set (max, min, abs, neg, if-then-else)
- Pre-computed backtest DataFrame (built once, not per evaluation)
"""

import math
import operator
import random
import time
from pathlib import Path
from typing import Dict, Tuple, List

import dill
import numpy as np
import pandas as pd
from backtesting import Backtest, Strategy
from deap import base, creator, gp, tools

# ─────────────────────────────────────────────────────────────────────────────
# 0. Constants
# ─────────────────────────────────────────────────────────────────────────────
RNG_SEED = 42
random.seed(RNG_SEED)
np.random.seed(RNG_SEED)

PAIRS = ["EURUSD", "GBPUSD", "AUDUSD", "USDJPY"]
ARG_NAMES = [f"{p}_{f}" for p in PAIRS for f in ("Open", "High", "Low", "Close")]

DATA_DIR = Path(".")

TRAIN_START = "2022-07-05 00:00:00"
TRAIN_END   = "2024-01-01 23:55:00"
VAL_START   = "2024-01-02 00:00:00"
VAL_END     = "2024-07-04 23:55:00"
TEST_START  = "2024-07-05 00:00:00"
TEST_END    = "2025-07-05 23:55:00"

# GP hyper-parameters
POP_SIZE  = 7500
N_GEN     = 15
P_CX      = 0.90
P_MUT     = 0.15
MAX_DEPTH = 8
MAX_LEN   = 60
ELITISM   = 10          # number of HoF individuals re-injected each generation
PARSIMONY_COEFF = 0.001 # penalty per tree node added to fitness

# Backtest settings
INITIAL_CASH   = 1_000_000
COMMISSION_PCT = 0.000015
POSITION_GRID  = 5_000
NO_TRADE_BAND  = 10

# Progress tracking
_evaluation_count = 0
_current_generation = 0
_start_time = None

# Pre-computed backtest DataFrames (set once in run_evolution / main)
_bt_train_df = None
_bt_val_df = None
_bt_test_df = None

# ─────────────────────────────────────────────────────────────────────────────
# 1. Data handling
# ─────────────────────────────────────────────────────────────────────────────
def _detect_datetime_column(df: pd.DataFrame) -> str:
    for col in df.columns:
        low = col.lower().replace(" ", "")
        if low in {"date", "datetime", "time", "timestamp", "gmttime"}:
            return col
    raise ValueError("No datetime column found.")

def load_pair_csv(symbol: str, path: Path, freq: str = "5min") -> pd.DataFrame:
    print(f"  Loading {symbol} from {path.name}...")
    df = pd.read_csv(path)

    date_col = _detect_datetime_column(df)
    df[date_col] = pd.to_datetime(df[date_col], dayfirst=True, utc=True, errors="coerce")
    df = df.dropna(subset=[date_col]).set_index(date_col)

    col_map = {}
    for col in df.columns:
        low = col.lower()
        if   low.startswith("open"):  col_map[col] = "Open"
        elif low.startswith("high"):  col_map[col] = "High"
        elif low.startswith("low"):   col_map[col] = "Low"
        elif low.startswith("close"): col_map[col] = "Close"

    df = df[list(col_map.keys())].rename(columns=col_map)
    df = df.resample(freq, label="right", closed="right").agg({
        "Open": "first", "High": "max", "Low": "min", "Close": "last",
    }).ffill()

    df.columns = [f"{symbol}_{c}" for c in df.columns]
    print(f"  {symbol}: {len(df)} bars")
    return df

def load_all_pairs(data_dir: Path, pairs: List[str] = PAIRS) -> pd.DataFrame:
    print(f"Loading {len(pairs)} pairs...")
    dfs = []
    for pair in pairs:
        csv_path = data_dir / f"{pair}_Candlestick_5_M_BID_05.07.2022-05.07.2025.csv"
        if not csv_path.exists():
            raise FileNotFoundError(csv_path)
        dfs.append(load_pair_csv(pair, csv_path))

    combined = pd.concat(dfs, axis=1).dropna()
    print(f"Dataset: {len(combined)} synchronized bars")
    return combined

def split_dataset(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train = df.loc[TRAIN_START:TRAIN_END].copy()
    val   = df.loc[VAL_START:VAL_END].copy()
    test  = df.loc[TEST_START:TEST_END].copy()
    print(f"Train: {len(train)} | Val: {len(val)} | Test: {len(test)} bars")
    return train, val, test

def prepare_backtest_df(df_slice: pd.DataFrame) -> pd.DataFrame:
    """Build the DataFrame that backtesting.py expects: USDJPY OHLC as
    primary columns (Open/High/Low/Close) plus all other pair columns."""
    usdjpy = df_slice[[c for c in df_slice.columns if c.startswith("USDJPY_")]].copy()
    usdjpy.columns = [c.replace("USDJPY_", "") for c in usdjpy.columns]
    extras = df_slice[[c for c in df_slice.columns if not c.startswith("USDJPY_")]]
    return usdjpy.join(extras)

# ─────────────────────────────────────────────────────────────────────────────
# 2. Helpers
# ─────────────────────────────────────────────────────────────────────────────
def round_grid(x: float, grid: int = POSITION_GRID) -> int:
    return int(round(x / grid) * grid)

def pct_to_units(percent: float, equity: float, price: float) -> float:
    return percent / 100.0 * equity / price

# ─────────────────────────────────────────────────────────────────────────────
# 3. Strategy
# ─────────────────────────────────────────────────────────────────────────────
class GPExposureStrategy(Strategy):
    commission, slippage = COMMISSION_PCT, 0.0
    expression = None

    def init(self):
        broker = self._broker
        equity_start = getattr(broker, "equity", getattr(broker, "_equity"))
        cash_half = equity_start / 2
        price0 = self.data.Close[0]
        qty = round_grid(cash_half / price0)
        if qty:
            self.buy(size=qty)
            self.sell(size=qty)
        self.current_pct = 0.0

    def next(self):
        inputs = []
        for name in ARG_NAMES:
            if name in self.data.df.columns:
                inputs.append(float(self.data.df[name].iloc[-1]))
            else:
                alt_name = name.replace("USDJPY_", "")
                if alt_name in self.data.df.columns:
                    inputs.append(float(self.data.df[alt_name].iloc[-1]))
                else:
                    raise RuntimeError(f"Column {name} or {alt_name} not found")

        desired = float(self.expression(*inputs))
        if abs(desired - self.current_pct) <= NO_TRADE_BAND:
            return

        broker = self._broker
        equity_now = getattr(broker, "equity", getattr(broker, "_equity"))
        price_now = self.data.Close[-1]
        target = pct_to_units(desired, equity_now, price_now)
        delta = target - self.position.size
        order = round_grid(delta)
        if order == 0:
            return
        if order > 0:
            self.buy(size=order)
        else:
            self.sell(size=-order)
        self.current_pct = desired

# ─────────────────────────────────────────────────────────────────────────────
# 4. GP Primitives (expanded)
# ─────────────────────────────────────────────────────────────────────────────
pset = gp.PrimitiveSet("FX", 16, prefix="inp")

# Arithmetic
pset.addPrimitive(operator.add, 2)
pset.addPrimitive(operator.sub, 2)
pset.addPrimitive(operator.mul, 2)

def protected_div(a, b):
    return a / b if abs(b) > 1e-8 else a
pset.addPrimitive(protected_div, 2)

# Trig & activation
pset.addPrimitive(math.sin, 1)
pset.addPrimitive(math.cos, 1)
pset.addPrimitive(math.tanh, 1)

# New: comparison & selection primitives
def greater(a, b):
    return 100.0 if a > b else -100.0
pset.addPrimitive(greater, 2)

def safe_max(a, b):
    return a if a > b else b
pset.addPrimitive(safe_max, 2, name="max2")

def safe_min(a, b):
    return a if a < b else b
pset.addPrimitive(safe_min, 2, name="min2")

def neg(a):
    return -a
pset.addPrimitive(neg, 1, name="neg")

def abs_val(a):
    return abs(a)
pset.addPrimitive(abs_val, 1, name="abs")

def if_then_else(cond, a, b):
    return a if cond > 0 else b
pset.addPrimitive(if_then_else, 3, name="ite")

# Ephemeral constant
pset.addEphemeralConstant("rand", lambda: random.uniform(-1.0, 1.0))

for i, name in enumerate(ARG_NAMES):
    pset.renameArguments(**{f"inp{i}": name})

# Fitness & Individual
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
# 5. Fitness evaluation (Sharpe-based + parsimony)
# ─────────────────────────────────────────────────────────────────────────────
PENALTY = 1e6

def evaluate_individual(individual, bt_df: pd.DataFrame) -> Tuple[float]:
    """Fitness = exp(-Sharpe) + parsimony penalty.
    Uses Sharpe ratio instead of raw return for risk-adjusted evolution.
    """
    global _evaluation_count, _current_generation, _start_time
    _evaluation_count += 1

    if _evaluation_count % 1000 == 0:
        elapsed = time.time() - _start_time if _start_time else 0
        total_evals = POP_SIZE * N_GEN
        progress = (_evaluation_count / total_evals) * 100
        print(f"  Gen {_current_generation}: {_evaluation_count:,}/{total_evals:,} "
              f"({progress:.1f}%) | {elapsed:.0f}s")

    try:
        func = toolbox.compile(expr=individual)
        GPExposureStrategy.expression = staticmethod(func)

        bt = Backtest(bt_df, GPExposureStrategy,
                      cash=INITIAL_CASH, commission=COMMISSION_PCT,
                      exclusive_orders=False, trade_on_close=True)
        stats = bt.run()

        total_return = stats["Return [%]"] / 100.0
        sharpe = stats["Sharpe Ratio"]
        n_trades = stats["# Trades"]
        nav_final = INITIAL_CASH * (1 + total_return)

        # Hard penalties
        if nav_final <= 0 or n_trades < 50 or math.isnan(sharpe):
            return (PENALTY,)

        # Sharpe-based fitness: lower is better
        # exp(-sharpe) maps sharpe=0 -> 1.0, sharpe=1 -> 0.37, sharpe=2 -> 0.14
        fitness = math.exp(-sharpe)

        # Parsimony pressure: penalise large trees
        fitness += PARSIMONY_COEFF * len(individual)

        return (fitness,)
    except Exception:
        return (PENALTY,)

# ─────────────────────────────────────────────────────────────────────────────
# 6. Evolutionary algorithm (with elitism)
# ─────────────────────────────────────────────────────────────────────────────
def custom_ea_with_elitism(population, toolbox, cxpb, mutpb, ngen,
                           stats=None, halloffame=None):
    """EA with elitism: re-injects top ELITISM individuals each generation."""
    global _current_generation, _start_time
    _start_time = time.time()

    print(f"Evolution: pop={len(population)}, gen={ngen}, "
          f"cx={cxpb}, mut={mutpb}, elitism={ELITISM}")

    # Evaluate initial population
    print("Evaluating initial population...")
    fitnesses = toolbox.map(toolbox.evaluate, population)
    for ind, fit in zip(population, fitnesses):
        ind.fitness.values = fit

    if halloffame is not None:
        halloffame.update(population)

    for gen in range(1, ngen + 1):
        _current_generation = gen
        gen_start = time.time()

        # Selection
        offspring = toolbox.select(population, len(population) - ELITISM)
        offspring = list(map(toolbox.clone, offspring))

        # Crossover
        for c1, c2 in zip(offspring[::2], offspring[1::2]):
            if random.random() < cxpb:
                toolbox.mate(c1, c2)
                del c1.fitness.values
                del c2.fitness.values

        # Mutation
        for mutant in offspring:
            if random.random() < mutpb:
                toolbox.mutate(mutant)
                del mutant.fitness.values

        # Evaluate new individuals
        invalid_ind = [ind for ind in offspring if not ind.fitness.valid]
        fitnesses = toolbox.map(toolbox.evaluate, invalid_ind)
        for ind, fit in zip(invalid_ind, fitnesses):
            ind.fitness.values = fit

        # Elitism: re-inject best from HoF (they keep their fitness)
        elite = [toolbox.clone(ind) for ind in halloffame[:ELITISM]]
        offspring.extend(elite)

        population[:] = offspring

        if halloffame is not None:
            halloffame.update(population)

        # Stats
        if stats is not None:
            record = stats.compile(population)
            gen_time = time.time() - gen_start
            total_time = time.time() - _start_time
            remaining = total_time * (ngen / gen) - total_time

            print(f"Gen {gen:02d}/{ngen} | "
                  f"best={record['fitness']['min']:.4f} | "
                  f"avg={record['fitness']['avg']:.4f} | "
                  f"size={record['size']['avg']:.0f} | "
                  f"{gen_time:.0f}s (ETA {remaining:.0f}s)")

    return population

def run_evolution(train_df: pd.DataFrame, n_gen=N_GEN, pop_size=POP_SIZE):
    global _bt_train_df
    _bt_train_df = prepare_backtest_df(train_df)

    toolbox.register("evaluate", evaluate_individual, bt_df=_bt_train_df)

    pop = toolbox.population(n=pop_size)
    hof = tools.HallOfFame(10, similar=lambda a, b: a == b)

    stats_fit = tools.Statistics(lambda ind: ind.fitness.values[0])
    stats_len = tools.Statistics(len)
    mstats = tools.MultiStatistics(fitness=stats_fit, size=stats_len)
    mstats.register("min", np.min)
    mstats.register("avg", np.mean)

    custom_ea_with_elitism(pop, toolbox, cxpb=P_CX, mutpb=P_MUT,
                           ngen=n_gen, stats=mstats, halloffame=hof)

    print(f"Evolution complete. HoF: {len(hof)} individuals")
    return hof

# ─────────────────────────────────────────────────────────────────────────────
# 7. Validation & test helpers
# ─────────────────────────────────────────────────────────────────────────────
def backtest_on_slice(individual, df_slice: pd.DataFrame, label: str):
    """Run backtest and print results."""
    func = toolbox.compile(expr=individual)
    GPExposureStrategy.expression = staticmethod(func)

    bt_df = prepare_backtest_df(df_slice)
    bt = Backtest(bt_df, GPExposureStrategy,
                  cash=INITIAL_CASH, commission=COMMISSION_PCT,
                  exclusive_orders=False, trade_on_close=True)
    stats = bt.run()

    print(f"\n=== {label} ===")
    print(f"  Return:      {stats['Return [%]']:.2f}%")
    print(f"  Sharpe:      {stats['Sharpe Ratio']:.3f}")
    print(f"  Sortino:     {stats['Sortino Ratio']:.3f}")
    print(f"  Max DD:      {stats['Max. Drawdown [%]']:.2f}%")
    print(f"  Trades:      {stats['# Trades']}")
    print(f"  Win Rate:    {stats['Win Rate [%]']:.1f}%")
    print(f"  Final Equity: ${stats['Equity Final [$]']:,.2f}")

    return stats

# ─────────────────────────────────────────────────────────────────────────────
# 8. Entry point
# ─────────────────────────────────────────────────────────────────────────────
def main():
    print("GP-FX-Trading: Genetic Programming USDJPY Strategy")
    print("=" * 55)

    # Load & split
    df_all = load_all_pairs(DATA_DIR)
    train_df, val_df, test_df = split_dataset(df_all)

    # Evolve
    hof = run_evolution(train_df)

    # Validate: pick best on validation Sharpe
    print("\nValidating HoF on out-of-sample data...")
    val_bt_df = prepare_backtest_df(val_df)
    val_scores = []
    for i, ind in enumerate(hof):
        score = evaluate_individual(ind, val_bt_df)[0]
        val_scores.append(score)
        print(f"  HoF #{i+1}: fitness={score:.4f}")

    idx_best = int(np.argmin(val_scores))
    best_ind = hof[idx_best]
    print(f"\nBest: HoF #{idx_best+1} | fitness={val_scores[idx_best]:.4f} | "
          f"tree size={len(best_ind)} nodes")

    # Test
    backtest_on_slice(best_ind, test_df, "TEST (Out-of-Sample)")

    # Save
    with open("best_individual.dill", "wb") as f:
        dill.dump(best_ind, f)
    print("\nSaved best_individual.dill")

    total_time = time.time() - _start_time if _start_time else 0
    print(f"Total: {_evaluation_count:,} evaluations in {total_time/60:.1f} minutes")

if __name__ == "__main__":
    main()
