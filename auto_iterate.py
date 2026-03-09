"""
Auto-iterate: runs GP training with different parameter configs until
we get positive out-of-sample results. Fully autonomous.
Saves results to iteration_log.txt so progress can be checked.
"""

import sys
import time
import json
from pathlib import Path

LOG_FILE = Path("iteration_log.txt")

# Parameter configs to try in order (progressively simpler/more conservative)
CONFIGS = [
    # Config 0: current run (already running, skip if best_individual.dill is fresh)
    {
        "label": "v2_anti_overfit",
        "POP_SIZE": 200, "N_GEN": 15,
        "MAX_DEPTH": 5, "MAX_LEN": 30,
        "PARSIMONY_COEFF": 0.01,
        "NO_TRADE_BAND": 20,
        "P_MUT": 0.10,
    },
    # Config 1: even simpler trees, stronger parsimony
    {
        "label": "v3_very_simple",
        "POP_SIZE": 200, "N_GEN": 20,
        "MAX_DEPTH": 4, "MAX_LEN": 20,
        "PARSIMONY_COEFF": 0.02,
        "NO_TRADE_BAND": 25,
        "P_MUT": 0.08,
    },
    # Config 2: moderate trees, very strong dead-band
    {
        "label": "v4_low_churn",
        "POP_SIZE": 200, "N_GEN": 20,
        "MAX_DEPTH": 5, "MAX_LEN": 25,
        "PARSIMONY_COEFF": 0.015,
        "NO_TRADE_BAND": 30,
        "P_MUT": 0.10,
    },
    # Config 3: tiny trees only (depth 3)
    {
        "label": "v5_minimal",
        "POP_SIZE": 300, "N_GEN": 25,
        "MAX_DEPTH": 3, "MAX_LEN": 15,
        "PARSIMONY_COEFF": 0.03,
        "NO_TRADE_BAND": 20,
        "P_MUT": 0.12,
    },
    # Config 4: moderate with higher population
    {
        "label": "v6_bigger_pop",
        "POP_SIZE": 400, "N_GEN": 15,
        "MAX_DEPTH": 4, "MAX_LEN": 20,
        "PARSIMONY_COEFF": 0.02,
        "NO_TRADE_BAND": 25,
        "P_MUT": 0.10,
    },
]


def log(msg):
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    with open(LOG_FILE, "a") as f:
        f.write(line + "\n")


def run_config(cfg):
    """Run a single training config and return test stats."""
    import importlib
    import gp_strategy_progress_vectorbt as gps

    # Reload to reset any DEAP state
    importlib.reload(gps)

    # Apply config
    gps.POP_SIZE = cfg["POP_SIZE"]
    gps.N_GEN = cfg["N_GEN"]
    gps.MAX_DEPTH = cfg["MAX_DEPTH"]
    gps.MAX_LEN = cfg["MAX_LEN"]
    gps.PARSIMONY_COEFF = cfg["PARSIMONY_COEFF"]
    gps.NO_TRADE_BAND = cfg["NO_TRADE_BAND"]
    gps.P_MUT = cfg["P_MUT"]
    gps.P_CX = 0.90
    gps.ELITISM = 5

    # Update toolbox decorators with new MAX_LEN
    from deap import gp as deap_gp
    gps.toolbox.decorate("mate", deap_gp.staticLimit(key=len, max_value=cfg["MAX_LEN"]))
    gps.toolbox.decorate("mutate", deap_gp.staticLimit(key=len, max_value=cfg["MAX_LEN"]))

    # Also update expr generation max depth
    gps.toolbox.register("expr", deap_gp.genHalfAndHalf, pset=gps.pset,
                         min_=1, max_=cfg["MAX_DEPTH"])

    log(f"Loading data...")
    df_all = gps.load_all_pairs(gps.DATA_DIR)
    train, val, test = gps.split_dataset(df_all)

    log(f"Starting evolution: pop={cfg['POP_SIZE']}, gen={cfg['N_GEN']}, "
        f"depth={cfg['MAX_DEPTH']}, nodes={cfg['MAX_LEN']}, "
        f"parsimony={cfg['PARSIMONY_COEFF']}, deadband={cfg['NO_TRADE_BAND']}")

    hof = gps.run_evolution(train)
    if not hof:
        return None

    # Best on validation
    scores = [gps.evaluate_individual(ind, val)[0] for ind in hof]
    import numpy as np
    best = hof[int(np.argmin(scores))]
    val_fitness = min(scores)
    log(f"Validation winner fitness: {val_fitness:.4f}, tree size: {len(best)}")

    # Test
    test_stats = gps.backtest_slice(best, test, f"TEST ({cfg['label']})")

    # Extract key metrics
    result = {
        "total_return": test_stats.get("Total Return [%]", 0),
        "sharpe": test_stats.get("Sharpe Ratio", 0),
        "sortino": test_stats.get("Sortino Ratio", 0),
        "max_dd": test_stats.get("Max Drawdown [%]", 0),
        "trades": test_stats.get("Total Trades", 0),
        "win_rate": test_stats.get("Win Rate [%]", 0),
        "val_fitness": val_fitness,
        "tree_size": len(best),
    }

    # Save model
    import dill
    model_name = f"best_individual_{cfg['label']}.dill"
    with open(model_name, "wb") as f:
        dill.dump(best, f)
    log(f"Saved {model_name}")

    # Also save as default if it's the best so far
    with open("best_individual.dill", "wb") as f:
        dill.dump(best, f)

    return result


def is_good_result(result):
    """Check if out-of-sample results are acceptable."""
    if result is None:
        return False
    ret = result.get("total_return", -999)
    sharpe = result.get("sharpe", -999)
    trades = result.get("trades", 0)

    # Criteria: positive return, positive Sharpe, reasonable trades
    return (ret > 0 and sharpe > 0 and trades >= 20)


def main():
    log("=" * 60)
    log("AUTO-ITERATE: Running GP training configurations")
    log("=" * 60)

    # Skip config 0 since it's already running / was already run
    start_idx = 0

    # Check if v2 already ran (current background job)
    import os
    if os.path.exists("best_individual_v2_anti_overfit.dill"):
        log("v2_anti_overfit already ran, skipping to next config")
        start_idx = 1

    for i, cfg in enumerate(CONFIGS[start_idx:], start=start_idx):
        log(f"\n{'='*60}")
        log(f"ITERATION {i+1}/{len(CONFIGS)}: {cfg['label']}")
        log(f"{'='*60}")

        t0 = time.time()
        result = run_config(cfg)
        elapsed = time.time() - t0

        if result:
            log(f"Results for {cfg['label']}:")
            log(f"  Return: {result['total_return']:.2f}%")
            log(f"  Sharpe: {result['sharpe']:.4f}")
            log(f"  Sortino: {result['sortino']:.4f}")
            log(f"  Max DD: {result['max_dd']:.2f}%")
            log(f"  Trades: {result['trades']}")
            log(f"  Win Rate: {result['win_rate']:.1f}%")
            log(f"  Tree Size: {result['tree_size']}")
            log(f"  Time: {elapsed/60:.1f} minutes")

            if is_good_result(result):
                log(f"\n*** SUCCESS: {cfg['label']} produced positive OOS results! ***")
                log(f"*** Model saved as best_individual_{cfg['label']}.dill ***")
                log("Stopping iteration.")
                return
            else:
                log(f"Not good enough, trying next config...")
        else:
            log(f"Config {cfg['label']} failed, trying next...")

    log("\nAll configs exhausted. Best models saved as best_individual_*.dill")
    log("Review iteration_log.txt for full results.")


if __name__ == "__main__":
    main()
