# Research data and provenance

The included extracts preserve the inputs for offline replication. The study uses the Toronto **virtual** zone. Ontario-wide demand and generation forecasts are explanatory inputs. Ontario-wide energy prices and historic HOEP are excluded.

| Input | Included fields and units | Public report |
|---|---|---|
| `toronto.csv` | Delivery date, hour ending, DA and RT creation times, hourly DA price, 12 real-time prices in CAD/MWh and a flag mask | [Day-ahead](https://reports-public.ieso.ca/public/DAHourlyZonal/) and [real-time](https://reports-public.ieso.ca/public/RealtimeZonalEnergyPrices/) |
| `ontario.csv` | Forecast delivery date and hour, creation time, directory posting timestamp, issue filename, demand, wind, solar and unavailable nuclear MW | [Adequacy3](https://reports-public.ieso.ca/public/Adequacy3/) |
| `sources.csv` | Original filenames, SHA-256 hashes of the raw XML, creation times and URLs | 90 DA, 360 RT and 48 forecast files |

The price extract covers September 24 through December 22, 2026. The forecast extract covers November 4 through December 22, excluding November 6. For November 6, a 09:08 day-before posting came after the decision. Earlier daily forecasts were only included where a version met the selection rule. The original 462 reports were collected December 18, 2026. The additional 36 reports for December 17–22 were collected December 23, 2026. All original CSV observations and source hashes were preserved. The XML archive rotates, so some links will expire or serve updated files. The CSV snapshots remain usable.

## Timing and quality controls

- The market day uses fixed EST. The 09:00 decision follows Toronto civil time, switching between EST and EDT. The adequacy collector selects the last version listed between 00:00 and 07:30 fixed EST on D−1. The builder checks both creation and directory times. It excludes dates with no such issue.
- The price parser selects the zonal price component for TORONTO:HUB. It requires each RT interval from 1 through 12 exactly once and rejects missing or non-finite values. Each delivery hour has a 12-bit mask. Bit zero denotes a flag on the first five-minute price. A set bit marks a nonzero IESO flag. Six price hours contain flags, including December 7 HE 17 during evaluation. All published RT values are retained. The mask is diagnostic and excluded from model features.
- The downloaded price files are the dated versions available at collection time. The reconstruction checks their creation times. For example, two October 21 hours were reissued after the October 22 decision. Affected October 23 features are therefore skipped. Actual historical receipt times and every earlier price revision are unavailable. For a forward test, archive raw bytes and timestamp first receipt.
- The seven-day mean uses exactly D−2 through D−8 at the same hour. It never silently substitutes a different day. MAE in the report is calculated across the complete set of hourly observations, with each hour weighted equally.

## Supplemental morning snapshot

The [December 24 example](../examples/2026-12-24/forecast.csv) uses the frozen price and forecast extracts through December 22 plus [four prior DA prices](../examples/2026-12-24/morning_da.csv) and [two morning forecasts](../examples/2026-12-24/morning_grid.csv). The [source manifest](../examples/2026-12-24/morning_sources.csv) records the three original report hashes. [Collection times](../examples/2026-12-24/collection.json) describe the successful download. The [audit](../examples/2026-12-24/audit.json) records the later offline reconstruction. Both came after 09:00 Toronto on December 23. No target prices are included in the example, and no simulated profit is assigned to it.

## Optional refresh for a new research window

Use recent, fully completed delivery dates in the public directory. The bundled replay needs no network refresh. This example uses relative dates to avoid depending on expired archive links. It stores a separate cache and analysis. Run in PowerShell from the project folder after the Windows setup.

```powershell
$end = (Get-Date).AddDays(-2).ToString('yyyy-MM-dd')
$start = (Get-Date).AddDays(-85).ToString('yyyy-MM-dd')
$python = ".\.venv\Scripts\python.exe"
& $python download.py $start $end
& $python forecasts.py $start $end
& $python snapshot.py $start $end --out fresh_data
& $python run.py --data fresh_data --out fresh_results --days 14
```

Each price date requests one day-ahead report and four real-time reports. The downloader caches existing files and limits concurrency. Rerunning the same command resumes missing downloads. Use a separate cache directory for an independent collection. If a file has aged out, choose a more recent start date. Archive availability varies. Each evaluation day needs four complete sequences of seven daily feature rows, plus 32 or more eligible training windows and 40 matched grid endpoints. The bundled replay uses 27 days. For a shorter pilot, use `--days 14` if enough contiguous history is available. Always state the dates and coverage of a new run.

The acquisition scripts operate on the public directory format and XML schema as inspected on the access date. If either changes, inspect one report and the selected timestamps before updating the parser. The included tests and interactive report are tied to the frozen example.

## Source notice

Copyright © 2004-2026 Independent Electricity System Operator, all rights reserved. This information is subject to the Terms of Use set out in the IESO’s website ([www.ieso.ca](https://www.ieso.ca/terms-of-use)).

Keep this notice with the extracts. See the [data directory](https://www.ieso.ca/Power-Data/Data-Directory), [adequacy field definitions](https://reports-public.ieso.ca/docrefs/helpfile/Adequacy3_h2.pdf) and [virtual zonal price definitions](https://reports-public.ieso.ca/docrefs/helpfile/RealtimeZonalEnergyPrices_h1.pdf). The model and analysis are independent of the IESO.
