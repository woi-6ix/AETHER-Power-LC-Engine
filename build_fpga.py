"""Build a Tang Nano 9K SRAM image without accessing any device."""

import argparse
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BUILD = ROOT / "build"
DEVICE = "GW1NR-LV9QN88PC6/I5"
FAMILY = "GW1N-9C"


def call(tool, args, log):
    exe = shutil.which(tool)
    if not exe:
        raise SystemExit(f"Cannot find {tool} on PATH. See hardware/README.md.")
    with (BUILD / log).open("w", encoding="utf-8") as stream:
        code = subprocess.run([exe, *args], stdout=stream, stderr=subprocess.STDOUT, cwd=ROOT)
    if code.returncode:
        raise SystemExit(f"{tool} failed. Read build/{log}.")


def main(native):
    BUILD.mkdir(exist_ok=True)
    # Never mistake a previous bitstream for a successful new build.
    for name in ("aether.json", "routed.json", "route.json", "aether.fs"):
        (BUILD / name).unlink(missing_ok=True)
    yosys = "yosys" if native else "yowasp-yosys"
    pnr = "nextpnr-himbaechel" if native else "yowasp-nextpnr-himbaechel-gowin"
    call(yosys, ["-s", "hardware/synth.ys"], "synth.log")
    call(
        pnr,
        [
            "--device",
            DEVICE,
            "--vopt",
            f"family={FAMILY}",
            "--vopt",
            "cst=hardware/board/tang9k.cst",
            "--freq",
            "27",
            "--seed",
            "918",
            "--json",
            "build/aether.json",
            "--write",
            "build/routed.json",
            "--report",
            "build/route.json",
        ],
        "route.log",
    )
    report = json.loads((BUILD / "route.json").read_text(encoding="utf-8"))
    clocks = list(report["fmax"].values())
    if len(clocks) != 1 or clocks[0]["constraint"] < 27 or clocks[0]["achieved"] < 27:
        raise SystemExit("27 MHz timing check failed. No bitstream created.")
    print(f"Post-route estimate {clocks[0]['achieved']:.2f} MHz. Target 27 MHz.")
    for key in ["LUT4", "DFF", "BSRAM", "MULT18X18"]:
        res = report["utilization"][key]
        print(f"{key} {res['used']}/{res['available']}")
    call("gowin_pack", ["-d", FAMILY, "-o", "build/aether.fs", "build/routed.json"], "pack.log")
    image = (BUILD / "aether.fs").read_bytes()
    if not image:
        raise SystemExit("Empty bitstream")
    print(f"Built build/aether.fs, SHA-256 {hashlib.sha256(image).hexdigest()}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--native", action="store_true", help="Use native Yosys and nextpnr-himbaechel"
    )
    main(p.parse_args().native)
