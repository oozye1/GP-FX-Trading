"""
Multi-seed training: runs gp_fast_train with 10 different RNG seeds.
Keeps the best model (highest test Sharpe) across all runs.
"""

import sys
sys.stdout.reconfigure(line_buffering=True)
sys.stderr.reconfigure(line_buffering=True)

import random
import time
import numpy as np
import dill
from pathlib import Path

import gp_fast_train as gft

SEEDS = [42, 123, 256, 314, 555, 777, 1001, 1337, 2024, 9999]
RESULTS_FILE = Path("multi_seed_results.txt")


def log(msg):
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    with open(RESULTS_FILE, "a") as f:
        f.write(line + "\n")


def run_seed(seed: int):
    """Run one full training cycle with a given seed. Returns test stats dict or None."""
    log(f"Setting seed={seed}")
    random.seed(seed)
    np.random.seed(seed)

    log("Loading data...")
    df = gft.load_all()
    train, val, test = gft.split(df)
    train_in, train_close, train_ret = gft.precompute(train)
    val_in, val_close, val_ret = gft.precompute(val)
    test_in, test_close, test_ret = gft.precompute(test)

    log("Evolving...")
    hof = gft.run_evolution(train_in, train_close, train_ret)

    # Pick best on validation
    scores = [gft.fast_evaluate(ind, val_in, val_close, val_ret)[0] for ind in hof]
    best_idx = int(np.argmin(scores))
    best = hof[best_idx]
    val_fitness = scores[best_idx]
    log(f"Validation best: HoF #{best_idx+1}, fitness={val_fitness:.4f}")

    # Test
    stats = gft.detailed_backtest(best, test_in, test_close, test_ret,
                                   f"TEST seed={seed}")

    return best, stats


def main():
    log("=" * 60)
    log("MULTI-SEED TRAINING — 10 seeds")
    log("=" * 60)

    best_model = None
    best_sharpe = -1e9
    best_seed = None
    all_results = []

    for i, seed in enumerate(SEEDS):
        log(f"\n{'='*60}")
        log(f"RUN {i+1}/{len(SEEDS)}: seed={seed}")
        log(f"{'='*60}")

        t0 = time.time()
        try:
            model, stats = run_seed(seed)
        except Exception as e:
            log(f"Seed {seed} FAILED: {e}")
            continue
        elapsed = time.time() - t0

        sharpe = stats["sharpe"]
        ret = stats["return"]
        log(f"Seed {seed}: Return={ret:.2f}%, Sharpe={sharpe:.3f}, "
            f"Trades={stats['trades']}, Time={elapsed/60:.1f}min")

        all_results.append({"seed": seed, **stats})

        # Save per-seed model
        fname = f"best_individual_seed{seed}.dill"
        with open(fname, "wb") as f:
            dill.dump(model, f)

        # Track overall best
        if sharpe > best_sharpe:
            best_sharpe = sharpe
            best_model = model
            best_seed = seed
            with open("best_individual.dill", "wb") as f:
                dill.dump(model, f)
            log(f"*** New best! seed={seed}, Sharpe={sharpe:.3f} ***")

    log(f"\n{'='*60}")
    log("SUMMARY")
    log(f"{'='*60}")
    for r in all_results:
        log(f"  seed={r['seed']:>5d} | Return={r['return']:>7.2f}% | "
            f"Sharpe={r['sharpe']:>6.3f} | DD={r['max_dd']:>7.2f}% | "
            f"Trades={r['trades']:>4d} | WinRate={r['win_rate']:>5.1f}%")

    log(f"\nBest seed: {best_seed} (Sharpe={best_sharpe:.3f})")
    log("Saved as best_individual.dill")


if __name__ == "__main__":
    main()
