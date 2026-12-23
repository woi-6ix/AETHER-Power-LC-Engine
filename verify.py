"""Generate reproducible vectors and test the RTL. Run from the project directory."""

import argparse
import random
import subprocess
from pathlib import Path
from hardware_vectors import prepare_hybrid
from board import golden_cases, packet, reply
from chip import infer, RAW_PER_CAD, WORDS

ROOT = Path(__file__).resolve().parent


def prepare():
    cases = golden_cases(ROOT / "results/requests.json")
    dest = ROOT / "build"
    dest.mkdir(exist_ok=True)
    prepare_hybrid(ROOT)
    rng = random.Random(918)
    vectors = []
    for case in cases:
        for flag in (0, case["words"][-1]):
            vectors.append(case["words"][:-1] + [flag])
    # Strict equality at the decision boundary, both signs and veto states.
    for q in [-257, -256, -255, 0, 255, 256, 257]:
        for flag in [0, 1]:
            vectors.append([0] * 360 + [q, 0, (2 * RAW_PER_CAD) >> 16, flag])
    for _ in range(40):
        vectors.append(
            [rng.randint(-32768, 32767) for _ in range(361)]
            + [rng.randint(-32768, 32767), rng.randint(0, 1023), rng.randrange(2)]
        )
    with (dest / "core.txt").open("w", encoding="ascii") as out:
        for words in vectors:
            assert len(words) == WORDS
            print(*infer(words), *words, file=out)
    with (dest / "uart.hex").open("w", encoding="ascii") as out:
        for code in range(3):
            case = next((r for r in cases if r["code"] == code), None)
            if case is None:
                # An alternative hurdle can leave a run with no bids or offers.
                words = [0] * 360 + [(0, 384, -384)[code], 0, 16, 0]
                raw, choice = infer(words)
                assert choice == code
                case = dict(raw=raw, code=choice, words=words)
            tag = 200 + code
            for byte in packet(case["words"], tag) + reply(tag, case["raw"], code):
                print(f"{byte:02x}", file=out)
    print(f"Prepared {len(vectors)} LSTM vectors and 3 complete UART examples.", flush=True)


def sim(name, paths, params=()):
    target = f"build/{name}.vvp"
    subprocess.run(
        ["iverilog", "-g2012", "-Wall", "-s", name, "-o", target, *params, *paths],
        check=True,
        cwd=ROOT,
    )
    subprocess.run(["vvp", target], check=True, cwd=ROOT)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--full", action="store_true", help="Also test with the actual 234-clock divider"
    )
    parser.add_argument("--vectors-only", action="store_true")
    args = parser.parse_args()
    prepare()
    if not args.vectors_only:
        core = ["hardware/rtl/lstm_core.sv"]
        fusion = core + ["hardware/rtl/hybrid_core.sv"]
        top = fusion + [
            "hardware/rtl/uart.sv",
            "hardware/rtl/aether_top.sv",
            "hardware/sim/uart_tb.sv",
        ]
        sim("tb", ["hardware/ridge_mac.sv", "hardware/tb.sv"])
        sim("core_tb", core + ["hardware/sim/core_tb.sv"])
        sim("hybrid_tb", fusion + ["hardware/sim/hybrid_tb.sv"])
        sim("uart_tb", top)
        if args.full:
            sim("uart_tb", top, ["-Puart_tb.DIV=234"])
