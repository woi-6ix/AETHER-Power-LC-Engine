"""Select vintage IESO forecasts using the report directory, never its undated latest file."""

import argparse
import csv
import re
from datetime import datetime, timedelta
from pathlib import Path

from download import BASE, ROOT, download, read_url

ADEQ = "Adequacy3"
# Explicit months keep this working on non-English Windows installations.
MONTHS = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()
PATTERN = re.compile(
    r'href="(PUB_Adequacy3_(\d{8})_v\d+\.xml)">[^<]*</a>\s+(\d+)-(\w+)-(\d{4}) (\d\d):(\d\d)'
)


def select_vintages(html, start, end):
    picks = {}
    for name, day, d, mon, y, h, m in PATTERN.findall(html):
        delivery = datetime.strptime(day, "%Y%m%d")
        if not start <= delivery.date() <= end:
            continue
        posted = datetime(int(y), MONTHS.index(mon) + 1, int(d), int(h), int(m))
        # Directory stamps in market time. Use the D-1 morning issue by 07:30 EST.
        earliest = delivery - timedelta(days=1)
        if earliest <= posted <= earliest + timedelta(hours=7, minutes=30):
            key = delivery.date().isoformat()
            picks[key] = max(picks.get(key, ("", "")), (posted.isoformat(), name))
    return dict(sorted(picks.items()))


def grab(start, end, cache, directory=None):
    html = directory.read_text() if directory else read_url(BASE + ADEQ + "/").decode()
    picks = select_vintages(html, start, end)
    if not picks:
        raise RuntimeError("No pre-auction versions in this date range. Try more recent dates.")
    download(cache, [(ADEQ, value[1]) for value in picks.values()])
    with (cache / "forecast_index.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["date", "posted_est", "filename"])
        for day, values in picks.items():
            writer.writerow([day, *values])
    print(f"Selected {len(picks)} pre-auction reports for {min(picks)} through {max(picks)}.")


if __name__ == "__main__":
    from datetime import date

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("start", type=date.fromisoformat)
    ap.add_argument("end", type=date.fromisoformat)
    ap.add_argument("--cache", type=Path, default=ROOT / "cache")
    ap.add_argument(
        "--directory", type=Path, help="Saved copy of the public Adequacy3 directory HTML"
    )
    args = ap.parse_args()
    grab(args.start, args.end, args.cache, args.directory)
