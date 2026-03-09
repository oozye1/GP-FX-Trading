"""
Single training run using the backtesting.py engine.
Patches constants BEFORE main() is called.
Run with: nohup python -u run_training.py > training_log.txt 2>&1 &
"""
import sys
sys.stdout.reconfigure(line_buffering=True)
sys.stderr.reconfigure(line_buffering=True)

import gp_strategy_progress as gps

# Patch constants for a feasible run (~2 hours)
gps.POP_SIZE = 200
gps.N_GEN = 10
gps.ELITISM = 5
gps.PARSIMONY_COEFF = 0.005
gps.MAX_DEPTH = 6
gps.MAX_LEN = 40
gps.NO_TRADE_BAND = 10

# Also update toolbox tree generation to respect new MAX_DEPTH
from deap import gp as dgp
gps.toolbox.register("expr", dgp.genHalfAndHalf, pset=gps.pset, min_=1, max_=gps.MAX_DEPTH)
gps.toolbox.decorate("mate", dgp.staticLimit(key=len, max_value=gps.MAX_LEN))
gps.toolbox.decorate("mutate", dgp.staticLimit(key=len, max_value=gps.MAX_LEN))

print(f"=== GP-FX Training (backtesting.py engine) ===", flush=True)
print(f"Pop: {gps.POP_SIZE}, Gen: {gps.N_GEN}, Depth: {gps.MAX_DEPTH}, "
      f"Nodes: {gps.MAX_LEN}, Parsimony: {gps.PARSIMONY_COEFF}", flush=True)

gps.main()
