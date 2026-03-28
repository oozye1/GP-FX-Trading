"""
GP-FX Multi-Pair Trading
=========================
Train a separate GP model for each of the 4 pairs (EURUSD, GBPUSD, AUDUSD, USDJPY).
All models use the same 16 inputs (cross-pair information).
Combine returns for a diversified portfolio.
"""

import sys
sys.stdout.reconfigure(line_buffering=True)
sys.stderr.reconfigure(line_buffering=True)

import math, random, time
from pathlib import Path

import dill
import numpy as np
import pandas as pd

# Reuse everything from gp_fast_train
from deap import tools
from gp_fast_train import (
    PAIRS, ARG_NAMES, DEAD_BAND, COMMISSION, PARSIMONY, PENALTY,
    POP_SIZE, N_GEN, P_CX, P_MUT, MAX_DEPTH, MAX_LEN, ELITISM,
    pset, toolbox, creator,
    load_all, split,
)


def precompute_pair(df_slice, pair):
    """Pre-compute arrays for a specific pair's close price."""
    input_arrays = [df_slice[c].to_numpy(dtype=np.float64) for c in ARG_NAMES]
    close = df_slice[f"{pair}_Close"].to_numpy(dtype=np.float64)
    returns = np.diff(close) / close[:-1]
    return input_arrays, close, returns


def fast_evaluate_pair(individual, input_arrays, close_prices, close_returns):
    """Same as fast_evaluate but accepts pre-computed pair data."""
    try:
        func = toolbox.compile(expr=individual)
        raw_signal = func(*input_arrays)
        if np.isscalar(raw_signal):
            return (PENALTY,)
        raw_signal = np.where(np.isfinite(raw_signal), raw_signal, 0.0)
        exposure = np.clip(raw_signal / 100.0, -1.0, 1.0)

        position = np.empty_like(exposure)
        position[0] = 0.0
        for i in range(1, len(exposure)):
            if abs(exposure[i] - position[i - 1]) > DEAD_BAND:
                position[i] = exposure[i]
            else:
                position[i] = position[i - 1]

        trades = np.abs(np.diff(position, prepend=0.0))
        strat_returns = position[:-1] * close_returns - COMMISSION * trades[:-1]

        bars_per_year = 365.25 * 24 * 12
        mean_ret = np.mean(strat_returns)
        std_ret = np.std(strat_returns)

        if std_ret < 1e-10 or np.isnan(mean_ret):
            return (PENALTY,)

        sharpe = (mean_ret / std_ret) * np.sqrt(bars_per_year)
        n_trades = np.sum(trades > 0.001)

        if n_trades < 10 or np.isnan(sharpe):
            return (PENALTY,)

        fitness = math.exp(-sharpe) + PARSIMONY * len(individual)
        return (fitness,)
    except Exception:
        return (PENALTY,)


def run_evolution_for_pair(pair, train_in, train_close, train_ret):
    """Run GP evolution for one pair."""
    def _eval(ind):
        return fast_evaluate_pair(ind, train_in, train_close, train_ret)

    pop = toolbox.population(n=POP_SIZE)
    hof = tools.HallOfFame(10, similar=lambda a, b: a == b)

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
        print(f"  [{pair}] Gen {gen:02d}/{N_GEN} | best={rec['min']:.4f} | "
              f"avg={rec['avg']:.2f} | {time.time()-g0:.1f}s (ETA {eta:.0f}s)",
              flush=True)

    return hof


def backtest_pair(individual, input_arrays, close, returns, label):
    """Backtest a single pair and return stats + strategy returns array."""
    func = toolbox.compile(expr=individual)
    raw = func(*input_arrays)
    raw = np.where(np.isfinite(raw), raw, 0.0)
    exposure = np.clip(raw / 100.0, -1.0, 1.0)

    position = np.empty_like(exposure)
    position[0] = 0.0
    for i in range(1, len(exposure)):
        if abs(exposure[i] - position[i - 1]) > DEAD_BAND:
            position[i] = exposure[i]
        else:
            position[i] = position[i - 1]

    trades = np.abs(np.diff(position, prepend=0.0))
    strat_returns = position[:-1] * returns - COMMISSION * trades[:-1]

    cum_returns = np.cumprod(1 + strat_returns)
    total_return = (cum_returns[-1] - 1) * 100

    bars_per_year = 365.25 * 24 * 12
    mean_r = np.mean(strat_returns)
    std_r = np.std(strat_returns)
    sharpe = (mean_r / std_r) * np.sqrt(bars_per_year) if std_r > 1e-10 else 0

    peak = np.maximum.accumulate(cum_returns)
    dd = (cum_returns - peak) / peak
    max_dd = np.min(dd) * 100

    n_trades = int(np.sum(trades > 0.001))

    print(f"\n=== {label} ===", flush=True)
    print(f"  Return:    {total_return:.2f}%", flush=True)
    print(f"  Sharpe:    {sharpe:.3f}", flush=True)
    print(f"  Max DD:    {max_dd:.2f}%", flush=True)
    print(f"  Trades:    {n_trades}", flush=True)
    print(f"  Tree Size: {len(individual)} nodes", flush=True)

    return {
        "return": total_return, "sharpe": sharpe, "max_dd": max_dd,
        "trades": n_trades, "strat_returns": strat_returns,
    }


def combined_portfolio_stats(all_strat_returns, label):
    """Compute stats for the equal-weight combined portfolio."""
    # Equal weight across pairs
    n_pairs = len(all_strat_returns)
    combined = sum(all_strat_returns) / n_pairs

    cum_returns = np.cumprod(1 + combined)
    total_return = (cum_returns[-1] - 1) * 100

    bars_per_year = 365.25 * 24 * 12
    mean_r = np.mean(combined)
    std_r = np.std(combined)
    sharpe = (mean_r / std_r) * np.sqrt(bars_per_year) if std_r > 1e-10 else 0

    peak = np.maximum.accumulate(cum_returns)
    dd = (cum_returns - peak) / peak
    max_dd = np.min(dd) * 100

    print(f"\n{'='*50}", flush=True)
    print(f"=== {label} — COMBINED PORTFOLIO ({n_pairs} pairs) ===", flush=True)
    print(f"{'='*50}", flush=True)
    print(f"  Return:    {total_return:.2f}%", flush=True)
    print(f"  Sharpe:    {sharpe:.3f}", flush=True)
    print(f"  Max DD:    {max_dd:.2f}%", flush=True)

    return {"return": total_return, "sharpe": sharpe, "max_dd": max_dd}


def main():
    print("GP-FX Multi-Pair Trading", flush=True)
    print(f"Pairs: {PAIRS}", flush=True)
    print(f"Pop={POP_SIZE}, Gen={N_GEN}, Depth={MAX_DEPTH}, Nodes={MAX_LEN}", flush=True)

    print("\nLoading data...", flush=True)
    df = load_all()
    train, val, test = split(df)
    print(f"Train: {len(train)} | Val: {len(val)} | Test: {len(test)}", flush=True)

    models = {}

    for pair in PAIRS:
        print(f"\n{'='*60}", flush=True)
        print(f"TRAINING: {pair}", flush=True)
        print(f"{'='*60}", flush=True)

        random.seed(42)
        np.random.seed(42)

        train_in, train_close, train_ret = precompute_pair(train, pair)
        val_in, val_close, val_ret = precompute_pair(val, pair)

        hof = run_evolution_for_pair(pair, train_in, train_close, train_ret)

        # Best on validation
        scores = [fast_evaluate_pair(ind, val_in, val_close, val_ret)[0] for ind in hof]
        best_idx = int(np.argmin(scores))
        best = hof[best_idx]
        print(f"\n{pair} validation best: HoF #{best_idx+1}, fitness={scores[best_idx]:.4f}",
              flush=True)

        models[pair] = best

        # Save per-pair model
        with open(f"best_individual_{pair}.dill", "wb") as f:
            dill.dump(best, f)

    # ── Test all pairs ──
    print(f"\n\n{'='*60}", flush=True)
    print("OUT-OF-SAMPLE TEST RESULTS", flush=True)
    print(f"{'='*60}", flush=True)

    test_returns = []
    train_returns = []

    for pair in PAIRS:
        test_in, test_close, test_ret = precompute_pair(test, pair)
        train_in, train_close, train_ret = precompute_pair(train, pair)

        test_stats = backtest_pair(models[pair], test_in, test_close, test_ret,
                                    f"TEST {pair}")
        test_returns.append(test_stats["strat_returns"])

        train_stats = backtest_pair(models[pair], train_in, train_close, train_ret,
                                     f"TRAIN {pair}")
        train_returns.append(train_stats["strat_returns"])

    # Combined portfolio
    combined_portfolio_stats(test_returns, "TEST")
    combined_portfolio_stats(train_returns, "TRAIN")

    # Save all models together
    with open("best_models_multi_pair.dill", "wb") as f:
        dill.dump(models, f)
    print("\nSaved best_models_multi_pair.dill", flush=True)


if __name__ == "__main__":
    main()
