# GP-FX-Trading

Genetic Programming system that evolves mathematical expression trees to trade USDJPY, using cross-pair signals from EURUSD, GBPUSD, AUDUSD, and USDJPY (5-minute OHLC bars).

Inspired by the ["19% return" FX research paper](https://github.com/ZiadFrancis/Genetics_Trading_Part_1).

## How It Works

1. **16 inputs** — Open, High, Low, Close for each of 4 FX pairs
2. **GP tree** evolves a math expression (add, sub, mul, div, sin, cos, tan, tanh, greater) that outputs a target USDJPY exposure in [-100%, +100%]
3. **Fitness** = `exp(-total_return)` — lower is better. Penalises blown accounts and low trade counts
4. **Dead-band filter** — only trades when desired exposure shifts by more than 10 percentage points
5. **Position grid** — orders rounded to nearest 5,000 units

## Files

| File | Description |
|------|-------------|
| `gp_strategy_progress.py` | Training script using `backtesting.py` engine |
| `gp_strategy_progress_vectorbt.py` | Training script using `vectorbt` engine (faster) |
| `strategy_01.ipynb` | Interactive notebook for experimentation |
| `trading_system_Load_Infer.py` | Load saved models, backtest, walk-forward analysis, live demo |

## Data

Place 5-minute OHLC CSVs in the project root:
```
EURUSD_Candlestick_5_M_BID_05.07.2022-05.07.2025.csv
GBPUSD_Candlestick_5_M_BID_05.07.2022-05.07.2025.csv
AUDUSD_Candlestick_5_M_BID_05.07.2022-05.07.2025.csv
USDJPY_Candlestick_5_M_BID_05.07.2022-05.07.2025.csv
```

Data periods:
- **Training**: 2022-07-05 to 2024-01-01
- **Validation**: 2024-01-02 to 2024-07-04
- **Test**: 2024-07-05 to 2025-07-05

## Setup

```bash
pip install pandas numpy backtesting deap dill matplotlib
# For vectorbt variant:
pip install vectorbt
```

## Usage

**Train a model:**
```bash
python gp_strategy_progress.py
```

**Backtest a saved model:**
```bash
python trading_system_Load_Infer.py
```

## GP Parameters

| Parameter | Value |
|-----------|-------|
| Population | 7,500 (script) / 400 (notebook) |
| Generations | 15 |
| Crossover rate | 90% |
| Mutation rate | 15% |
| Max tree depth | 8 |
| Max tree nodes | 60 |
| Tournament size | 3 |

## License

MIT
