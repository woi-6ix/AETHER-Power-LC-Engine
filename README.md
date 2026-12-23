# AETHER — Power Trading LSTM Engine

**AION Quant Labs · Ontario electricity research · v0.3 · December 23, 2026**

AETHER forecasts the Toronto virtual zone’s hourly real-time price minus its day-ahead price. It evaluates Lorentzian Classification (LC), a two-state hidden Markov model (HMM), the original LSTM and equal-weight combinations. The same Sipeed Tang Nano 9K image can run LC + HMM, all three together, or the original LSTM. Training stays on the PC.

**Main finding.** On November 26 through December 22, LC + HMM earned a simulated CAD 625.07 after assumed costs. It beat the LSTM by CAD 87.60 and trailed selling every hour by CAD 28.84. It made 105 sales, no purchases and three passes. The strategy mostly reproduced the prevailing direction. This sample does not establish an edge.

## Where to start

- **Explore the replay.** Download the repository and open [AETHER_Report.html](AETHER_Report.html) locally. Switch between the main 27 days and the expanded 31 days. Change the assumed cost or select any hour to see its neighbors, regime estimate, prices and simulated P&L.
- **Trace a decision.** The following commands use the Python 3.12 standard library and the included reference files. A serial port is optional.
- **Try the FPGA.** Follow the [pin schematic and Windows guide](docs/AETHER_Tang_Nano_9K.pdf) and [hardware instructions](hardware/README.md). The routed image and digital simulations passed. Physical testing remains open.

```powershell
py -3.12 inspect_hour.py 2026-12-15 19
py -3.12 board.py --mode pair
py -3.12 board.py --mode hybrid
```

On December 15, HE19, five of seven neighbors had negative spreads. The HMM assigned a 99.8% probability to the higher grid pressure state, yet both state-specific historical means were negative. LC + HMM predicted −6.26 CAD/MWh. The actual spread reached +85.26. Its sale lost CAD 86.26 including assumed costs. The LSTM passed. This hour illustrates why the state probability alone cannot tell us which direction to trade.

## Results

Four one-hour decisions per delivery day, HE17–20 in fixed EST. Each simulated position assumes 1 MW cleared in full for one hour. A bid earns the spread, an offer earns its negative, and each cleared MWh costs an illustrative CAD 1. AETHER bids above +2 CAD/MWh, offers below −2 and passes on ties or inside the band. No orders were placed.

| Model or rule | Trades / 108 | MAE, CAD/MWh | Net, CAD | Max daily drawdown, CAD |
|---|---:|---:|---:|---:|
| **LC + HMM** | **105** | **12.35** | **625.07** | **165.28** |
| LSTM + LC + HMM | 104 | 11.92 | 564.51 | 165.28 |
| LSTM | 88 | 11.88 | 537.47 | 86.99 |
| LC | 102 | 12.45 | 597.53 | 139.11 |
| HMM | 105 | 13.12 | 607.38 | 165.28 |
| LSTM + LC | 91 | 11.79 | 527.32 | 156.31 |
| LSTM + HMM | 98 | 12.00 | 584.96 | 159.11 |
| Euclidean kNN | 99 | 12.65 | 578.12 | 138.82 |
| Matched hourly mean | 107 | 12.80 | 619.82 | 165.28 |
| Matched hourly median | 108 | 14.58 | 653.91 | 165.28 |
| Price trees | 95 | 11.36 | 541.30 | 141.57 |
| Grid trees | 98 | 11.99 | 591.78 | 147.32 |
| Always sell | 108 | — | 653.91 | 165.28 |
| Always pass | 0 | — | 0.00 | 0.00 |

**Where the difference came from.** Compared with selling every hour, LC + HMM skipped December 17 HE17 and December 18 HE17 and HE19. The skipped sales would have netted CAD 15.625, −0.3875 and 13.605. On the other 105 hours it made exactly the same decision. Compared with the LSTM, it had greater drawdown and higher absolute forecast error. LC beat matched Euclidean neighbors by CAD 19.41 on seven changed actions. HMM trailed the matched hourly mean by CAD 12.44 on two changed actions.

| Window | Hours | LC + HMM | Three models | LSTM | Always sell |
|---|---:|---:|---:|---:|---:|
| Nov 26 – Dec 16 | 84 | 473.43 | 473.43 | 559.47 | 473.43 |
| Dec 17–22 | 24 | 151.64 | 91.08 | −22.00 | 180.48 |
| Main, Nov 26 – Dec 22 | 108 | 625.07 | 564.51 | 537.47 | 653.91 |
| Earlier start, Nov 22 – Dec 22 | 124 | 463.49 | 402.94 | 375.90 | 492.34 |

All figures above are simulated CAD. The 31-day check adds four older days to the exact same 27-day replay. It is the earliest start supported by the frozen LSTM history. LC + HMM drawdown rose to CAD 368.15. The dates overlap, and all windows are retrospective. The new model design was developed after the original sample had been studied.

[Full results](results/summary.csv) include RMSE, spread sign accuracy on nonzero outcomes, profitable fraction of traded hours after costs, best and worst days. [Paired comparisons](results/comparisons.csv) show the same actions recosted at CAD 0, 1 and 3 per MWh. For LC + HMM versus LSTM, the central 95% of 5,000 resampled net differences ranged from −251.05 to +395.51 CAD. The resampling uses circular blocks of three delivery days and seed 918. It preserves the four hours together. This is a sensitivity check on a short season, with no adjustment for multiple comparisons. See [changed actions](results/deviations.csv), [periods](results/periods.csv) and [the longer window](results/window31.csv).

## How the models work

The engine trains separately for each decision morning. LC and HMM use the most recent 64 or fewer complete eligible evenings, with 20–46 evenings in the main replay. The original LSTM has its own seven-day window requirement. The models share evaluation dates, decision clock and transaction assumptions.

1. **LC** compares the same delivery hour across eligible days. It uses weekend status, the previous DA price, two-day lagged spread, seven-day mean spread, residual demand, residual ramp, wind and unavailable nuclear capacity. Standardize per hour using training data alone, then clip to ±6. Rank by the sum of `log1p(abs(x − y))` across features, with older dates winning exact ties. Use the median of seven neighbors. A forecast above or below the hurdle requires at least four of seven outcomes beyond it. The displayed positive and negative counts refer to zero. The search uses exact neighbors and power-specific inputs.
2. **HMM** uses one observation per day, the four-hour mean of demand less wind and solar plus unavailable nuclear MW. This pressure proxy omits other generation, imports and network constraints. The two fitted states are ordered by lower and higher mean pressure. Training uses 20 Baum-Welch passes, Gaussian emissions, a 0.10 standardized variance floor and one pseudo-transition per cell. Gaps restart from equal probabilities. The model uses filtered training probabilities to estimate an hourly spread for each state, shrinking it toward the pooled hour mean with four pseudo-days. It then filters the D−1 and D forecast inputs without their outcomes. Its forecast weights the two means by the final probabilities.
3. **Blends** average forecasts in CAD/MWh with equal weights and apply the original threshold once. There are no weights selected for the best replay P&L. The optional LSTM sell veto remains a separate comparison. The same-hour mean, median and Euclidean kNN use the same eligible history as LC and HMM. No news or sentiment input was used, since the frozen sample lacks a timestamped article archive.

[Neighbor dates, distances and probabilities](results/signals.csv) and [daily model parameters](results/hybrid_models.json) expose each prediction. The fixed-point models matched all 108 decisions for each blend in the main window. Maximum absolute differences were 0.0252 CAD/MWh for the pair and 0.04695 for the three-model blend. Rounding can change future neighbors or threshold decisions.

## Reproduce the experiment

Windows PowerShell, from this folder. A CPU build of PyTorch is enough. The first installation requires internet access. After installation the reference run is offline.

```powershell
py -3.12 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
& $py -m pip install -r requirements-tested.txt
& $py -m unittest discover -s tests -v
& $py run.py --out fresh_results
& $py sensitivity.py --out fresh_results --verify-paper
& $py paper.py 2026-12-22
```

Linux with Python 3.12. For macOS use the default PyPI index for torch.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m pip install -r requirements-tested.txt
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python run.py --out fresh_results
.venv/bin/python sensitivity.py --out fresh_results --verify-paper
.venv/bin/python paper.py 2026-12-22
```

The bundled reference used Python 3.12.16 on Linux and PyTorch 2.8.0+cpu. Some tree splits and floating-point results can vary by platform. Use the bundled [test cases](results/requests.json) for bit-exact hardware verification. To regenerate the bundled outputs intentionally, run `python run.py`, `python sensitivity.py --verify-paper` and `python report/build.py` in that order. Use separate output folders for other assumptions, for example `python run.py --cost 3 --threshold 2 --out sensitivity/cost3`. The interactive report holds decisions fixed as costs vary.

The sensitivity command checks every overlapping result and independently rebuilds each morning after removing future prices. It reconciled 1,984 saved actions and net results across 16 rules, four hours and 31 days. For one example involving later data, use `python paper.py 2026-12-24 --morning examples/2026-12-24`. The [saved example](examples/2026-12-24/forecast.csv) was reconstructed after the cutoff. It is excluded from the backtest. See [the paper workflow](ROADMAP.md) for collection, settlement and cumulative results.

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
| [hybrid.py](hybrid.py), [regime.py](regime.py) | Neighbor search, daily state estimation and blend weights |
| [diagnostics.py](diagnostics.py), [sensitivity.py](sensitivity.py) | Matched deltas, start-date check and independent paper reconciliation |
| [paper.py](paper.py), [settle.py](settle.py), [ledger.py](ledger.py) | Save decisions, score them and compare dated runs |
| [chip.py](chip.py), [hybrid_chip.py](hybrid_chip.py), [board.py](board.py) | Integer references, USB commands and verification |
| [hardware](hardware/README.md) | RTL, package constraints, clock, tests and compiled image |
| [Research plan](ROADMAP.md) | Forward logging, falsification criteria and board measurements |

Market details are based on the IESO [Introduction to Virtual Trading, sections 4–7](https://www.ieso.ca/-/media/Files/IESO/Document-Library/training/Introduction-to-Virtual-Trading.pdf) and [public data directory](https://www.ieso.ca/Power-Data/Data-Directory). This is independent research. The IESO has no role in the model or conclusions.

Copyright © 2004-2026 Independent Electricity System Operator, all rights reserved. This information is subject to the Terms of Use set out in the IESO’s website ([www.ieso.ca](https://www.ieso.ca/terms-of-use)).
