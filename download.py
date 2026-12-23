"""Fetch named IESO public reports to a local cache, with bounded concurrency."""

import argparse
import threading
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, timedelta
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

BASE = "https://reports-public.ieso.ca/public/"
DA = "DAHourlyZonal"
RT = "RealtimeZonalEnergyPrices"
HOURS = (17, 18, 19, 20)
ROOT = Path(__file__).resolve().parent
_lock = threading.Lock()
_last_request = 0.0


def market_files(start, end):
    day = start
    while day <= end:
        yield DA, f"PUB_{DA}_{day:%Y%m%d}.xml"
        for hour in HOURS:
            yield RT, f"PUB_{RT}_{day:%Y%m%d}{hour:02d}.xml"
        day += timedelta(days=1)


def read_url(url):
    global _last_request
    with _lock:
        time.sleep(max(0, _last_request + 0.45 - time.monotonic()))
        _last_request = time.monotonic()
    req = Request(url, headers={"User-Agent": "AETHER/0.2 academic-power-market-research"})
    with urlopen(req, timeout=28) as response:
        return response.read()


def fetch_one(cache, folder, name):
    path = cache / name
    if path.exists():
        return
    for attempt in range(3):
        try:
            raw = read_url(f"{BASE}{folder}/{name}")
            if ET.fromstring(raw).get("docID") != folder:
                raise ValueError("Unexpected report type")
            tmp = path.with_suffix(".part")
            tmp.write_bytes(raw)
            tmp.replace(path)
            return
        except (HTTPError, URLError, OSError, ET.ParseError, ValueError) as exc:
            if attempt == 2 or (isinstance(exc, HTTPError) and exc.code in (400, 401, 403, 404)):
                raise
            if isinstance(exc, HTTPError) and exc.code == 429:
                time.sleep(max(30, int(exc.headers.get("Retry-After", "30"))))
            else:
                time.sleep(2 ** (attempt + 1))


def download(cache, pairs):
    cache.mkdir(exist_ok=True, parents=True)
    pairs = list(dict.fromkeys(pairs))
    failures = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        jobs = {pool.submit(fetch_one, cache, *pair): pair[1] for pair in pairs}
        for i, job in enumerate(as_completed(jobs), 1):
            try:
                job.result()
            except Exception as exc:
                failures.append(jobs[job])
                print(jobs[job], exc, flush=True)
                if len(failures) >= 10:
                    for f in jobs:
                        f.cancel()
                    raise RuntimeError(
                        "Stopped after repeated errors. Check dates and connectivity."
                    ) from exc
            if i % 20 == 0 or i == len(jobs):
                print(f"{i}/{len(jobs)} checked, {len(failures)} errors", flush=True)
    if failures:
        raise RuntimeError(
            f"Missing reports: {failures}. Run again to resume or use recent dates."
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("start", type=date.fromisoformat)
    ap.add_argument("end", type=date.fromisoformat)
    ap.add_argument("--cache", type=Path, default=ROOT / "cache")
    args = ap.parse_args()
    if not 0 <= (args.end - args.start).days < 90:
        ap.error("Choose 1 to 90 consecutive market dates.")
    download(args.cache, market_files(args.start, args.end))
