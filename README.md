# AETHER — Power Trading LSTM Engine

**AION Quant Labs · Ontario electricity research · v0.2 · December 23, 2026**

AETHER estimates the gap between real-time and day-ahead electricity prices in the Toronto virtual zone. A small PyTorch LSTM learns from past prices and morning grid forecasts. The Sipeed Tang Nano 9K runs the same network in fixed-point arithmetic. This release includes a routed SRAM image for the Basic Kit, an offline replay and a serial verification tool.

**Status** — The software, HDL simulations and open-source FPGA build have passed. The image still needs a physical board test. The software has no order submission, brokerage credentials, or automated trading connection.

## Three ways to start

1. **Explore the results.** Open [AETHER_Report.html](AETHER_Report.html) in a browser. Select *Last 6 days*. Compare the LSTM with always selling, and change the assumed trading cost. Select any cell in the heat map for one forecast and the realized prices.
2. **Trace one decision.** In the extracted AETHER folder, run the commands below with Python 3.12. Both use only the standard library.
3. **Try the board.** Follow the [schematic and first-test guide](docs/AETHER_Tang_Nano_9K.pdf). The [hardware notes](hardware/README.md) include build instructions, serial framing and troubleshooting. The first USB test uses the supplied image and saved historical inputs. No model training is needed.

```powershell
py -3.12 inspect_hour.py 2026-12-15 19
py -3.12 board.py
```

On December 15, HE 19, real-time averaged CAD 144.85/MWh and day-ahead cleared at CAD 59.59/MWh. The LSTM predicted −1.07 and passed under the ±2 rule. The price-only trees predicted −2.80 and sold, losing CAD 86.26 after assumed costs. The LSTM missed the spike too. Its decision happened to keep it out of this trade.

## What changed in v0.2

- The new PyTorch network uses 7 daily steps, 12 features per step, 4 hidden units, one linear output and 293 trainable parameters. Daily model and scaler snapshots are in [results/lstm.json](results/lstm.json).
- The FPGA computes the complete recurrent network and scores one hour per request. A hardware multiplier is shared across gates. The original ridge circuit remains an independent simulation benchmark.
- The frozen sample now contains 90 price days, 4,320 five-minute Toronto prices and 48 eligible grid forecasts from [498 IESO source reports](data/sources.csv). The six added days are reported separately.
- A 90th-percentile model can veto a proposed sale. This experiment skipped 31 sales and reduced simulated net P&L by CAD 298.22. It is disabled by default in the board test. Both variants remain in the comparison.
- [paper.py](paper.py) can produce a dated forecast without tomorrow’s prices or tonight’s real-time outcomes. [settle.py](settle.py) checks saved decisions against later prices without fitting the model again. [ROADMAP.md](ROADMAP.md) explains how to run the pair.

## What the replay found

Each morning is a new fit. Each position assumes a fully cleared 1 MW for one hour, with CAD 1 per traded MWh in total costs. Skipped hours have zero cost. The last six days are additional retrospective observations. They were not a live trading trial.

| Rule | Original 21 days, CAD | Added 6 days, CAD | All 27 days, CAD | MAE, CAD/MWh | Max daily drawdown, CAD |
|---|---:|---:|---:|---:|---:|
| LSTM | +559.47 | −22.00 | +537.47 | 11.88 | 86.99 |
| LSTM with sell veto | +307.09 | −67.84 | +239.25 | 11.88 | 113.15 |
| Price-only trees | +478.33 | +62.97 | +541.30 | 11.36 | 141.57 |
| Grid trees | +468.66 | +123.12 | +591.78 | 11.99 | 147.32 |
| Always sell | +473.43 | +180.48 | +653.91 | — | 165.28 |
| Always pass | 0 | 0 | 0 | — | 0 |

The LSTM earned CAD 116.44 less than always selling under these assumptions. It had a smaller daily drawdown. A single season, four correlated hours per day and an initially small training set leave substantial uncertainty. The study shows no reliable trading advantage. See [all comparisons](results/periods.csv), [daily cutoffs](results/cutoffs.csv), [individual decisions](results/decisions.csv) and [risk diagnostics](results/risk.csv).

## Reproduce the experiment

Windows PowerShell, from this folder. A CPU build of PyTorch is enough. The first installation requires internet access. After installation the reference run is offline.

```powershell
py -3.12 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
& $py -m pip install -r requirements-tested.txt
& $py -m unittest discover -s tests -v
& $py run.py --out fresh_results
& $py paper.py 2026-12-22
```

Linux with Python 3.12. For macOS use the default PyPI index for torch.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m pip install -r requirements-tested.txt
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python run.py --out fresh_results
.venv/bin/python paper.py 2026-12-22
```

The bundled reference used Python 3.12.16 on Linux and PyTorch 2.8.0+cpu. Some tree splits and floating-point results can vary by platform. Use the bundled [test cases](results/requests.json) for bit-exact hardware verification. To regenerate the bundled outputs intentionally, run `python run.py` and then `python report/build.py`. Use separate output folders for other assumptions, for example `python run.py --cost 3 --threshold 2 --out sensitivity/cost3`. The interactive report holds decisions fixed as costs vary.

## What was available at the decision time

The target is the mean of twelve real-time virtual zonal prices minus the hourly day-ahead price, in CAD/MWh. A virtual bid earns this spread. A virtual offer earns its negative. AETHER simulates a bid above +2 and an offer below −2. Threshold ties pass. The replay covers hours ending 17–20 in fixed EST, from 16:00 to 20:00. It assumes at most four separate 1 MWh positions on a delivery day.

- **Decision time.** For delivery day D, the cutoff is 09:00 Toronto civil time on D−1. Convert that clock to fixed EST before comparing report timestamps. Training outcomes must be from D−2 or earlier and available before the cutoff. The model cannot see the target clearing prices.
- **Feature window.** For each of the seven consecutive dates ending on D, reconstruct the same hour using only information that preceded that date’s cutoff. Eight calendar and price inputs cover weekend status, three hour indicators, the previous day’s DA price, spreads at lags two and seven, and mean spread for lags two through eight. Four physical inputs cover residual demand, its one-hour change, wind and unavailable nuclear capacity. Residual demand equals forecast demand less wind and solar. The D−1 morning grid issue must be available by 07:30 fixed EST. A missing date breaks the sequence.
- **Fit.** Scale each feature on the flattened training windows only, clip to ±6 standard deviations and divide the target by 32. Fit from scratch with seed 918, 24 full-batch AdamW steps, learning rate 0.015, weight decay 0.01, gradient norm limit 1 and smooth L1 loss with beta 0.5. Training grew from 48 to 152 eligible windows. No hyperparameters were optimized against the extension.
- **Benchmarks.** Compare with ridge, Huber gradient-boosted trees and simple trading rules. The aligned tree baseline has the same training endpoints as the LSTM. Other matched grid and price models use all eligible grid rows. The long price ridge uses additional historical prices.
- **Risk experiment.** A separate 90th-percentile boosted tree, fitted to the LSTM endpoints, can block a sale when its upper forecast exceeds +25 CAD/MWh. It cannot create buys or reverse positions. Ten of 108 observations exceeded the predicted quantile. This is a model estimate with no guaranteed loss limit.

No bid curves, clearing probabilities, partial fills, uplift schedule, market impact, credit, collateral or financing costs are represented. Public prices may differ from final settlement statements. Historical file timestamps approximate availability. Actual market participation has registration and prudential requirements.

## Files and references

| Location | Purpose |
|---|---|
| [Data notes](data/README.md) | Refresh steps, date conventions, quality flags and source lineage |
| [engine.py](engine.py) and [sequence.py](sequence.py) | Causal features, split rules, fitted models and export |
| [experiment.py](experiment.py), [run.py](run.py) | Risk comparison, P&L, costs, drawdown and output tables |
| [chip.py](chip.py), [board.py](board.py) | Integer reference, USB commands and verification |
| [hardware](hardware/README.md) | RTL, package constraints, clock, tests and compiled image |
| [Research plan](ROADMAP.md) | Forward logging, falsification criteria and board measurements |

Market details are based on the IESO [Introduction to Virtual Trading, sections 4–7](https://www.ieso.ca/-/media/Files/IESO/Document-Library/training/Introduction-to-Virtual-Trading.pdf) and [public data directory](https://www.ieso.ca/Power-Data/Data-Directory). This is independent research. The IESO has no role in the model or conclusions.

Copyright © 2004-2026 Independent Electricity System Operator, all rights reserved. This information is subject to the Terms of Use set out in the IESO’s website ([www.ieso.ca](https://www.ieso.ca/terms-of-use)).
