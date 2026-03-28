"""
GP-FX Trading System — Load & Infer
====================================
Load a trained GP model and run inference / backtesting.
Uses the same pure-numpy engine as gp_fast_train.py.
"""

import math
import time
import warnings
from pathlib import Path
from datetime import datetime
from typing import Dict, Optional

import dill
import numpy as np
import pandas as pd

# Import shared primitives, toolbox, and helpers from the training module
from gp_fast_train import (
    PAIRS, ARG_NAMES, DEAD_BAND, COMMISSION,
    pset, toolbox,
    load_all, split, precompute, fast_evaluate, detailed_backtest,
)

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────────────────────
# 1. Model Loading
# ─────────────────────────────────────────────────────────────────────────────

class GPModelManager:
    """Load, inspect, and use a trained GP model."""

    def __init__(self, model_path: str = "best_individual.dill"):
        self.model_path = model_path
        self.model = None
        self.compiled_func = None
        self.loaded_at = None

    def load_model(self) -> bool:
        try:
            with open(self.model_path, "rb") as f:
                self.model = dill.load(f)
            self.compiled_func = toolbox.compile(expr=self.model)
            self.loaded_at = datetime.now()
            print(f"Model loaded: {self.model_path}")
            print(f"  Tree size: {len(self.model)} nodes")
            if self.model.fitness.values:
                print(f"  Fitness:   {self.model.fitness.values[0]:.6f}")
            return True
        except FileNotFoundError:
            print(f"Model not found: {self.model_path}")
            return False
        except Exception as e:
            print(f"Error loading model: {e}")
            return False

    def get_signal(self, market_data: Dict[str, float]) -> float:
        """Get raw GP signal from a single bar of market data."""
        if self.compiled_func is None:
            raise ValueError("Model not loaded")
        inputs = [market_data[name] for name in ARG_NAMES]
        return float(self.compiled_func(*inputs))

    def get_model_info(self) -> Dict:
        if self.model is None:
            return {"loaded": False}
        return {
            "loaded": True,
            "tree_size": len(self.model),
            "fitness": self.model.fitness.values[0] if self.model.fitness.values else None,
            "loaded_at": self.loaded_at,
            "model_path": self.model_path,
        }


# ─────────────────────────────────────────────────────────────────────────────
# 2. Numpy-based Backtesting (same engine as training)
# ─────────────────────────────────────────────────────────────────────────────

def backtest_model(model_path: str = "best_individual.dill",
                   data_dir: Path = Path("."),
                   period: str = "test"):
    """
    Run a full backtest on train/val/test using the fast numpy engine.

    Parameters
    ----------
    model_path : path to .dill file
    data_dir   : folder containing the CSV data files
    period     : "train", "val", "test", or "all"
    """
    print(f"Loading model: {model_path}")
    mgr = GPModelManager(model_path)
    if not mgr.load_model():
        return None

    print("Loading data...")
    df = load_all(data_dir)
    train, val, test = split(df)

    slices = {}
    if period in ("train", "all"):
        slices["TRAIN"] = train
    if period in ("val", "all"):
        slices["VALIDATION"] = val
    if period in ("test", "all"):
        slices["TEST (out-of-sample)"] = test

    results = {}
    for label, df_slice in slices.items():
        inp, close, rets = precompute(df_slice)
        stats = detailed_backtest(mgr.model, inp, close, rets, label)
        results[label] = stats

    return results


# ─────────────────────────────────────────────────────────────────────────────
# 3. Production Trading Bot (signal generation)
# ─────────────────────────────────────────────────────────────────────────────

class ProductionTradingBot:
    """
    Lightweight bot that tracks position and emits trade signals.
    Feed it market data bar-by-bar via process_bar().
    """

    def __init__(self, model_path: str = "best_individual.dill"):
        self.mgr = GPModelManager(model_path)
        self.position = 0.0      # current exposure [-1, 1]
        self.trade_history = []

    def initialize(self) -> bool:
        return self.mgr.load_model()

    def process_bar(self, market_data: Dict[str, float]) -> Dict:
        """
        Process one bar of market data.

        Parameters
        ----------
        market_data : dict mapping ARG_NAMES → float values
                      e.g. {"EURUSD_Open": 1.08, ..., "USDJPY_Close": 155.3}

        Returns
        -------
        dict with keys: signal, exposure, position, trade_size, should_trade
        """
        raw_signal = self.mgr.get_signal(market_data)
        if not np.isfinite(raw_signal):
            raw_signal = 0.0
        exposure = np.clip(raw_signal / 100.0, -1.0, 1.0)

        # Dead-band filter
        should_trade = abs(exposure - self.position) > DEAD_BAND
        trade_size = 0.0

        if should_trade:
            trade_size = exposure - self.position
            self.position = exposure
            self.trade_history.append({
                "timestamp": datetime.now(),
                "action": "BUY" if trade_size > 0 else "SELL",
                "size": abs(trade_size),
                "exposure": exposure,
                "price": market_data.get("USDJPY_Close", 0),
            })

        return {
            "signal": raw_signal,
            "exposure": exposure,
            "position": self.position,
            "trade_size": trade_size,
            "should_trade": should_trade,
        }

    def get_status(self) -> Dict:
        return {
            "position": self.position,
            "total_trades": len(self.trade_history),
            "model_info": self.mgr.get_model_info(),
        }


# ─────────────────────────────────────────────────────────────────────────────
# 4. Generate signals for a DataFrame slice
# ─────────────────────────────────────────────────────────────────────────────

def generate_signals(model_path: str, df: pd.DataFrame) -> pd.DataFrame:
    """
    Vectorised signal generation for a whole DataFrame.
    Returns a DataFrame with columns: signal, exposure, position.
    """
    mgr = GPModelManager(model_path)
    if not mgr.load_model():
        raise RuntimeError("Could not load model")

    inputs = [df[c].to_numpy(dtype=np.float64) for c in ARG_NAMES]
    raw = mgr.compiled_func(*inputs)
    raw = np.where(np.isfinite(raw), raw, 0.0)
    exposure = np.clip(raw / 100.0, -1.0, 1.0)

    # Dead-band filter
    position = np.empty_like(exposure)
    position[0] = 0.0
    for i in range(1, len(exposure)):
        if abs(exposure[i] - position[i - 1]) > DEAD_BAND:
            position[i] = exposure[i]
        else:
            position[i] = position[i - 1]

    return pd.DataFrame({
        "signal": raw,
        "exposure": exposure,
        "position": position,
    }, index=df.index)


# ─────────────────────────────────────────────────────────────────────────────
# 5. Main — run when executed directly
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("GP-FX Trading System — Backtest")
    print("=" * 50)
    backtest_model(period="all")
