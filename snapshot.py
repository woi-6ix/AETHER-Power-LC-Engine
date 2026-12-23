"""Parse IESO XML, check the requested dates and hours, and freeze replay inputs."""

import argparse
import csv
import hashlib
import math
import xml.etree.ElementTree as ET
from datetime import date, datetime, timedelta
from pathlib import Path

from download import BASE, DA, HOURS, ROOT, RT
from forecasts import ADEQ

ZONE = "TORONTO:HUB"


def number(node, tag):
    value = float(node.findtext(tag, default="nan"))
    if not math.isfinite(value):
        raise ValueError(f"Missing or invalid {tag} in {node.tag}")
    return value


def document(path, kind, day, manifest):
    raw = path.read_bytes()
    root = ET.fromstring(raw)
    for node in root.iter():
        node.tag = node.tag.split("}")[-1]
    body = root.find("DocBody")
    created = root.findtext("DocHeader/CreatedAt")
    if root.get("docID") != kind or (
        body.findtext("DeliveryDate") or body.findtext("DELIVERYDATE")
    ) != str(day):
        raise ValueError(f"Wrong date/type in {path}")
    datetime.fromisoformat(created)
    manifest.append(
        dict(
            file=path.name,
            sha256=hashlib.sha256(raw).hexdigest(),
            created_est=created,
            url=f"{BASE}{kind}/{path.name}",
        )
    )
    return created, body


def one(matches, context):
    matches = list(matches)
    if len(matches) != 1:
        raise ValueError(f"Expected one {context}, found {len(matches)}")
    return matches[0]


def day_ahead(body):
    zone = one((z for z in body.iter("TransactionZone") if z.findtext("ZoneName") == ZONE), ZONE)
    component = one(
        (c for c in zone.iter("Components") if c.findtext("PriceComponent") == "Zonal Price"),
        "zonal price",
    )
    result = {}
    for hour in HOURS:
        row = one(
            (r for r in component.iter("DeliveryHour") if r.findtext("Hour") == str(hour)),
            f"HE{hour}",
        )
        if number(row, "FLAG") != 0:
            raise ValueError(f"Flagged DA at HE{hour}. Review the report before proceeding.")
        result[hour] = number(row, "LMP")
    return result


def real_time(body, hour):
    if body.findtext("DELIVERYHOUR") != str(hour):
        raise ValueError("Wrong delivery hour in RT report")
    zone = one((z for z in body.iter("TransactionZone") if z.findtext("ZoneName") == ZONE), ZONE)
    rows = sorted(zone.iter("IntervalPrice"), key=lambda r: int(r.findtext("Interval")))
    if [int(r.findtext("Interval")) for r in rows] != list(range(1, 13)):
        raise ValueError("Need 12 distinct five-minute intervals")
    # Keep prices as published. Store nonzero flags as a 12-bit mask for review.
    flags = sum((number(row, "FlagNo") != 0) << i for i, row in enumerate(rows))
    return {
        "flag_mask": flags,
        **{f"rt{i:02d}": number(row, "ZonalPrice") for i, row in enumerate(rows, 1)},
    }


def physical(body):
    paths = {"demand_mw": "ForecastDemand/OntarioDemand/ForecastOntDemand/Demand"}
    for fuel, subtype in [
        ("Wind", "Forecasts/Forecast"),
        ("Solar", "Forecasts/Forecast"),
        ("Nuclear", "Outages/Outage"),
    ]:
        label = "nuclear_outage_mw" if fuel == "Nuclear" else fuel.lower() + "_mw"
        paths[label] = (
            f"ForecastSupply/InternalResources/InternalResource[FuelType='{fuel}']/{subtype}"
        )
    for h in (min(HOURS) - 1, *HOURS):
        row = dict(he=h)
        for name, path in paths.items():
            row[name] = number(
                one(
                    (n for n in body.findall(path) if n.findtext("DeliveryHour") == str(h)), name
                ),
                "EnergyMW",
            )
        yield row


def write_csv(file, rows):
    with file.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def build(cache, out, start, end):
    reports, prices, grid = [], [], []
    day = start
    while day <= end:
        da_at, body = document(cache / f"PUB_{DA}_{day:%Y%m%d}.xml", DA, day, reports)
        da = day_ahead(body)
        for hour in HOURS:
            rt_at, body = document(
                cache / f"PUB_{RT}_{day:%Y%m%d}{hour:02d}.xml", RT, day, reports
            )
            prices.append(
                dict(
                    date=day,
                    he=hour,
                    da_est=da_at,
                    rt_est=rt_at,
                    da=da[hour],
                    **real_time(body, hour),
                )
            )
        day += timedelta(days=1)
    with (cache / "forecast_index.csv").open(encoding="utf-8") as f:
        for ref in csv.DictReader(f):
            day = date.fromisoformat(ref["date"])
            if not start <= day <= end:
                continue
            created, body = document(cache / ref["filename"], ADEQ, day, reports)
            gate = datetime.combine(day - timedelta(days=1), datetime.min.time()).replace(
                hour=7, minute=30
            )
            if max(datetime.fromisoformat(t) for t in (created, ref["posted_est"])) > gate:
                raise ValueError(f"Late forecast {ref['filename']}")
            for values in physical(body):
                grid.append(
                    dict(
                        date=day,
                        created_est=created,
                        posted_est=ref["posted_est"],
                        filename=ref["filename"],
                        **values,
                    )
                )
    if not prices or not grid:
        raise ValueError("Empty snapshot")
    out.mkdir(exist_ok=True, parents=True)
    for name, rows in [("toronto.csv", prices), ("ontario.csv", grid), ("sources.csv", reports)]:
        write_csv(out / name, rows)
    print(
        f"{len(reports)} source files, {len(prices)} zone-hours, {len(grid) // 5} morning forecasts"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("start", type=date.fromisoformat)
    parser.add_argument("end", type=date.fromisoformat)
    parser.add_argument("--cache", type=Path, default=ROOT / "cache")
    parser.add_argument("--out", type=Path, default=ROOT / "fresh_data")
    args = parser.parse_args()
    build(args.cache, args.out, args.start, args.end)
