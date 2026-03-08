"""
GP-FX-Trading — vectorbt edition (fast vectorised evaluation)
=============================================================
Same GP logic as gp_strategy_progress.py but uses vectorbt's vectorised
engine for much faster fitness evaluation. Single-process.

Improvements: Sharpe fitness, elitism, parsimony pressure, expanded primitives.
"""

import math, operator, random, time
from pathlib import Path
from typing import Tuple, List

import dill
import numpy as np
import pandas as pd
import vectorbt as vbt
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

TRAIN_START, TRAIN_END = "2022-07-05 00:00:00", "2024-01-01 23:55:00"
VAL_START,   VAL_END   = "2024-01-02 00:00:00", "2024-07-04 23:55:00"
TEST_START,  TEST_END  = "2024-07-05 00:00:00", "2025-07-05 23:55:00"

POP_SIZE, N_GEN = 1000, 15
P_CX, P_MUT     = 0.90, 0.15
MAX_DEPTH, MAX_LEN = 8, 60
ELITISM    = 10
PARSIMONY_COEFF = 0.001

INITIAL_CASH   = 1_000_000
COMMISSION_PCT = 0.000015
NO_TRADE_BAND  = 10

_eval_count = 0
_gen_start_time = None

# ─────────────────────────────────────────────────────────────────────────────
# 1. Data utilities
# ─────────────────────────────────────────────────────────────────────────────
def _detect_datetime_column(df: pd.DataFrame) -> str:
    for c in df.columns:
        if c.lower().replace(" ", "") in {"date", "datetime", "time", "timestamp", "gmttime"}:
            return c
    raise ValueError("Could not find a datetime column")

def load_pair_csv(symbol: str, path: Path, freq="5min") -> pd.DataFrame:
    df = pd.read_csv(path)
    tscol = _detect_datetime_column(df)
    df[tscol] = pd.to_datetime(df[tscol], dayfirst=True, utc=True, errors="coerce")
    df = df.dropna(subset=[tscol]).set_index(tscol)

    mapper = {}
    for c in df.columns:
        l = c.lower()
        if   l.startswith("open"):  mapper[c] = "Open"
        elif l.startswith("high"):  mapper[c] = "High"
        elif l.startswith("low"):   mapper[c] = "Low"
        elif l.startswith("close"): mapper[c] = "Close"
    df = df[list(mapper)].rename(columns=mapper)

    df = df.resample(freq, label="right", closed="right").agg(
        {"Open": "first", "High": "max", "Low": "min", "Close": "last"}
    ).ffill()

    df.columns = [f"{symbol}_{c}" for c in df.columns]
    return df

def load_all_pairs(folder: Path, pairs=PAIRS):
    dfs = []
    for pair in pairs:
        csv = folder / f"{pair}_Candlestick_5_M_BID_05.07.2022-05.07.2025.csv"
        if not csv.exists():
            raise FileNotFoundError(csv)
        dfs.append(load_pair_csv(pair, csv))
    return pd.concat(dfs, axis=1).dropna()

def split_dataset(df: pd.DataFrame):
    return (df.loc[TRAIN_START:TRAIN_END],
            df.loc[VAL_START:VAL_END],
            df.loc[TEST_START:TEST_END])

# ─────────────────────────────────────────────────────────────────────────────
# 2. GP Primitives (expanded, vectorised)
# ─────────────────────────────────────────────────────────────────────────────
def vdiv(a, b):
    return np.divide(a, b, out=np.copy(a), where=np.abs(b) > 1e-8)

def gtpct(a, b):
    return np.where(a > b, 100.0, -100.0)

def vmax(a, b):
    return np.maximum(a, b)

def vmin(a, b):
    return np.minimum(a, b)

def vneg(a):
    return -a

def vabs(a):
    return np.abs(a)

def vite(cond, a, b):
    return np.where(cond > 0, a, b)

pset = gp.PrimitiveSet("FX", 16, prefix="inp")

for op in (np.add, np.subtract, np.multiply):
    pset.addPrimitive(op, 2)

pset.addPrimitive(vdiv, 2, name="pdiv")

for f, name in [(np.sin, "sin"), (np.cos, "cos"), (np.tanh, "tanh")]:
    pset.addPrimitive(f, 1, name=name)

pset.addPrimitive(gtpct, 2, name="gtpct")
pset.addPrimitive(vmax, 2, name="max2")
pset.addPrimitive(vmin, 2, name="min2")
pset.addPrimitive(vneg, 1, name="neg")
pset.addPrimitive(vabs, 1, name="abs")
pset.addPrimitive(vite, 3, name="ite")

pset.addEphemeralConstant("rand", lambda: random.uniform(-1, 1))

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
# 3. Vectorbt fitness (Sharpe-based + parsimony)
# ─────────────────────────────────────────────────────────────────────────────
PENALTY = 1e6

def _simulate(price: pd.Series, weights: pd.Series):
    return vbt.Portfolio.from_orders(
        price, size=weights, price=price,
        size_type='targetpercent',
        fees=COMMISSION_PCT,
        init_cash=INITIAL_CASH,
        freq="5min"
    )

def evaluate_individual(ind: creator.Individual,
                        df_slice: pd.DataFrame) -> Tuple[float]:
    global _eval_count
    _eval_count += 1

    try:
        func = toolbox.compile(expr=ind)
        cols = [df_slice[c].to_numpy(dtype="float64") for c in ARG_NAMES]
        desired_pct = func(*cols)

        desired_pct = np.where(np.isfinite(desired_pct), desired_pct, 0.)
        desired_pct = np.clip(desired_pct, -100., 100.)
        weights = desired_pct / 100.0

        # Dead-band filter
        delta = np.abs(np.diff(weights, prepend=weights[0]))
        weights[delta < NO_TRADE_BAND / 100] = np.nan
        weights = pd.Series(weights, index=df_slice.index).ffill().fillna(0.)

        port = _simulate(df_slice["USDJPY_Close"], weights)

        total_ret = port.total_return()
        sharpe = port.sharpe_ratio()
        n_trades = port.stats()["Total Trades"]
        final_val = port.value().iloc[-1]

        if np.isnan(total_ret) or final_val <= 0 or n_trades < 20 or np.isnan(sharpe):
            return (PENALTY,)

        # Sharpe-based fitness + parsimony
        fitness = math.exp(-sharpe) + PARSIMONY_COEFF * len(ind)
        return (fitness,)

    except Exception as e:
        return (PENALTY,)

def evaluate_with_train(ind):
    return evaluate_individual(ind, evaluate_with_train.df)

# ─────────────────────────────────────────────────────────────────────────────
# 4. EA with elitism
# ─────────────────────────────────────────────────────────────────────────────
def run_evolution(train_df):
    evaluate_with_train.df = train_df
    toolbox.register("evaluate", evaluate_with_train)

    pop = toolbox.population(n=POP_SIZE)
    hof = tools.HallOfFame(10, similar=lambda a, b: a == b)

    stats = tools.Statistics(lambda ind: ind.fitness.values[0])
    stats.register("min", np.min)
    stats.register("avg", np.mean)

    global _eval_count, _gen_start_time
    _eval_count, _gen_start_time = 0, time.time()

    # Evaluate initial population
    for ind in pop:
        ind.fitness.values = toolbox.evaluate(ind)
    hof.update(pop)

    for gen in range(1, N_GEN + 1):
        gen_start = time.time()

        # Selection (leave room for elite)
        offspring = list(map(toolbox.clone,
                             toolbox.select(pop, len(pop) - ELITISM)))

        # Crossover
        for c1, c2 in zip(offspring[::2], offspring[1::2]):
            if random.random() < P_CX:
                toolbox.mate(c1, c2)
                del c1.fitness.values, c2.fitness.values

        # Mutation
        for m in offspring:
            if random.random() < P_MUT:
                toolbox.mutate(m)
                del m.fitness.values

        # Evaluate new individuals
        invalid = [i for i in offspring if not i.fitness.valid]
        for ind in invalid:
            ind.fitness.values = toolbox.evaluate(ind)

        # Elitism: re-inject HoF best
        elite = [toolbox.clone(ind) for ind in hof[:ELITISM]]
        offspring.extend(elite)

        pop[:] = offspring
        hof.update(pop)

        record = stats.compile(pop)
        elapsed = time.time() - _gen_start_time
        print(f"Gen {gen:02d}/{N_GEN} | min {record['min']:.4f} | "
              f"avg {record['avg']:.4f} | evals {_eval_count} | {time.time()-gen_start:.0f}s")

    return hof

# ─────────────────────────────────────────────────────────────────────────────
# 5. Backtest helper
# ─────────────────────────────────────────────────────────────────────────────
def backtest_slice(individual, df_slice, label):
    func = toolbox.compile(expr=individual)
    cols = [df_slice[c].values for c in ARG_NAMES]
    weights = func(*cols) / 100.0
    delta = np.abs(np.diff(weights, prepend=weights[0]))
    weights[delta < NO_TRADE_BAND / 100] = np.nan
    weights = pd.Series(weights, index=df_slice.index).ffill().fillna(0.)

    pf = _simulate(df_slice["USDJPY_Close"], weights)
    st = pf.stats()

    print(f"\n=== {label} ===")
    for key in ["Total Return [%]", "Sharpe Ratio", "Sortino Ratio",
                "Max Drawdown [%]", "Total Trades", "Win Rate [%]"]:
        if key in st:
            print(f"  {key}: {st[key]}")
    for key in ["Equity Final [$]", "Final Value [$]"]:
        if key in st:
            print(f"  {key}: {st[key]}")
            break

    return st

# ─────────────────────────────────────────────────────────────────────────────
# 6. Main
# ─────────────────────────────────────────────────────────────────────────────
def main():
    print("GP-FX-Trading (vectorbt engine)")
    df_all = load_all_pairs(DATA_DIR)
    train, val, test = split_dataset(df_all)

    hof = run_evolution(train)
    if not hof:
        raise RuntimeError("HoF is empty")

    # Best on validation
    scores = [evaluate_individual(ind, val)[0] for ind in hof]
    best = hof[int(np.argmin(scores))]
    print(f"\nValidation winner fitness: {min(scores):.4f}")

    backtest_slice(best, test, "TEST (out-of-sample)")

    with open("best_individual.dill", "wb") as f:
        dill.dump(best, f)
    print("Saved best_individual.dill")

if __name__ == "__main__":
    main()
