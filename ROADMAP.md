# AETHER development plan

## 1. Record the first real board result

Use the [three-page hardware guide](docs/AETHER_Tang_Nano_9K.pdf) and the included SRAM image. Log the date, board revision, image SHA-256, OS, loader version, UART port, match count and round-trip median and maximum. Test a single example first, then all 108 unfiltered and all 108 filtered decisions. If any reply differs, save the failing date, HE, request, raw score and action. Inspect the frame before changing model weights.

| Check | Reference | Physical result |
|---|---|---|
| Boot | LED1 blinks, no decision until a complete frame | Pending |
| 2026-12-22 HE 19 | BID, +5.7597 CAD/MWh | Pending |
| Plain / filtered | 108 of 108 exact integer matches per run | Pending |
| Round trip | About 64.4 ms of nominal serial traffic plus compute and host overhead | Pending |

## 2. Save a forecast before seeing the result

Use the trained-model environment from the README. Start with this offline reproduction, which computes the four predictions without using the delivery prices.

```powershell
$py = ".\.venv\Scripts\python.exe"
& $py paper.py 2026-12-22
```

For a new date, use the next Toronto delivery day. Run from the directory with the seed data. The following Windows example requests only public reports and saves a unique timestamped folder. Run after the morning forecast issue is posted and early enough to finish before 09:00 Toronto time. The vintage selection allows reports through 07:30 fixed EST, which is 08:30 Toronto time during daylight saving.

```powershell
$toronto = [TimeZoneInfo]::ConvertTimeBySystemTimeZoneId([DateTime]::UtcNow, "Eastern Standard Time")
$delivery = $toronto.AddDays(1).ToString("yyyy-MM-dd")
& $py paper.py $delivery --fetch
```

The collector fills any gap in the seed through D−2, retrieves D−1 day-ahead prices and checks the last two mornings’ grid forecasts. It never requests target prices or D−1 real-time results. Each output folder includes a forecast CSV, fitted model, hardware requests and UTC audit. A run saved after the cutoff is labeled as a reconstruction. The receipt timestamp bounds the download batch. It cannot establish the first historical availability of older reports.

If reports are missing, stale or outside the public archive, log the missed decision and keep it separate from completed forecasts. Never fill a missing morning with a later forecast. For older seeds, [refresh the snapshot](data/README.md) using a separate folder, then supply it through `--data fresh_data`. The public archive rotates. Retain the timestamped raw cache. The script does not schedule itself or send orders.

## 3. Score an untouched period

After the delivery hours finish, pass the dated folder printed by `paper.py` to `settle.py`. For the December 22 reconstruction, this example selects the latest December 22 run. For a forward evaluation use the specific folder saved before the cutoff, and add `--fetch` to obtain public outcomes after delivery.

```powershell
$run = Get-ChildItem paper_runs -Directory -Filter '2026-12-22_*' | Sort-Object Name | Select-Object -Last 1
& $py settle.py $run.FullName
```

The scorer rejects a changed forecast file, requires four ordered hours and never retrains the model. Each score has a new folder. It records gross P&L, cost scenarios, the plain and fixed decisions, the filtered hardware rule, always selling, always passing and price flags. These are hypothetical results based on public prices.

Keep the LSTM, ±2 CAD/MWh hurdle, CAD 1/MWh cost, four hours and 1 MW per hour fixed for the next 30 eligible delivery days. Keep the quantile veto as a separate experiment. Record the always-sell and always-pass benchmarks in advance. Thirty days is a first checkpoint. Continue through multiple seasons before drawing a trading conclusion.

- After delivery, join each saved forecast to its later published Toronto price by date and hour. Verify all 12 RT intervals and keep price flags. Use the saved action, even after a new model fit.
- Report MAE, total net P&L, worst day, maximum daily drawdown, the change versus always selling and missed days. Report results at costs of 0, 1 and 3 CAD/MWh without changing decisions. Treat a day as the sampling unit.
- Investigate what drove December 17–22. The plain LSTM bought eight times while the original 21-day period had four buys. Check the forecast error on buys and sales separately. Do not optimize on those six days.
- For a new feature, archive residual-demand forecasts for the same delivery hour at 17:00 EST on D−2 and by 07:30 EST on D−1. Compare their change on exactly matched observations against an unchanged baseline. Keep later reports out of the inputs.

## 4. Reduce transfer time before adding logic

One frame sends the entire daily model for one hour. The serial link accounts for most of the estimated turnaround. A useful next experiment is to cache the 277 model words once per day and send four windows against a checked model ID. Require an acknowledgement, verify the ID on every result, reject a missing model after reset and rerun the same parity suite. Compare complete PC-to-board time with the CPU using identical inputs. No speedup or physical power result is established yet.
