"""AETHER local parity test. No trading connection. Serial writes require --port."""

import argparse
import json
import statistics
import struct
import time
from pathlib import Path

import hybrid_chip as hw
from chip import ACTIONS, RAW_PER_CAD, WORDS, infer

ROOT = Path(__file__).resolve().parent
SYNC = bytes.fromhex("a754")
EXTENDED = bytes.fromhex("a75b")
RESPONSE = SYNC[::-1]


def crc8(data):
    crc = 0
    for v in data:
        crc ^= v
        for _ in range(8):
            crc = ((crc << 1) ^ (7 if crc & 128 else 0)) & 255
    return crc


def packet(words, tag):
    if len(words) == hw.TOTAL:
        body = struct.pack(f"<B{hw.TOTAL}h", tag, *words)
        return EXTENDED + body + bytes([crc8(EXTENDED[1:] + body)])
    body = struct.pack(f"<B{WORDS}h", tag, *words)
    return SYNC + body + bytes([crc8(body)])


def reply(tag, score, action):
    body = bytes([tag]) + score.to_bytes(5, "little", signed=True) + bytes([action])
    return RESPONSE + body + bytes([crc8(body)])


def unpack(frame, tag):
    if len(frame) != 10 or frame[:2] != RESPONSE:
        raise ValueError("Missing or malformed 10-byte response. Check the port and LED6.")
    if frame[2] != tag or crc8(frame[2:-1]) != frame[-1] or frame[8] > 2:
        raise ValueError("Invalid response tag, CRC or action")
    return int.from_bytes(frame[3:8], "little", signed=True), frame[8]


def golden_cases(path, mode="lstm"):
    cases = json.loads(Path(path).read_text(encoding="utf-8"))
    if not cases:
        raise ValueError("No cases")
    for case in cases:
        expected = case["raw"], case["code"]
        if mode == "pair":
            case["words"] = hw.pair_only(case["words"])
            expected = case["pair_raw"], case["pair_code"]
            case["raw"], case["code"] = expected
        if mode not in ("lstm", "hybrid", "pair"):
            raise ValueError("Unknown mode")
        model = infer if mode == "lstm" else hw.hybrid_infer
        if model(case["words"]) != expected:
            raise ValueError(f"Reference data mismatch for {case['date']} HE{case['he']}")
    return cases


def run(cases, port=None, filtered=False):
    device, times = None, []
    if port:
        import serial

        device = serial.Serial(port, 115200, timeout=2, write_timeout=2)
    try:
        if device:
            time.sleep(0.6)
            device.reset_input_buffer()
        counts = [0, 0, 0]
        for i, case in enumerate(cases):
            words = case["words"].copy()
            if len(words) == hw.TOTAL:
                if filtered:
                    raise ValueError("Sell veto applies to standalone LSTM only")
                expected = hw.hybrid_infer(words)
                scale = hw.PAIR_PER_CAD if words[363] else hw.PER_CAD
            else:
                if not filtered:
                    words[-1] = 0
                expected = infer(words)
                scale = RAW_PER_CAD
            tag = i % 256
            payload = packet(words, tag)
            if device:
                start = time.perf_counter()
                if device.write(payload) != len(payload):
                    raise IOError("Short write")
                frame = device.read(10)
                times.append(1000 * (time.perf_counter() - start))
            else:
                # Codec check only. RTL is exercised separately by verify.py.
                frame = reply(tag, *expected)
            result = unpack(frame, tag)
            if result != expected:
                raise ValueError(
                    f"{case['date']} HE{case['he']}: got {result}, expected {expected}"
                )
            counts[result[1]] += 1
            if len(cases) <= 4:
                print(
                    f"{case['date']} HE{case['he']}  {result[0] / scale:+.4f} CAD/MWh  {ACTIONS[result[1]]}"
                )
        label = "Board" if device else "Host only (no hardware)"
        print(
            f"{label} | {len(cases)} matches | PASS {counts[0]} BID {counts[1]} OFFER {counts[2]}"
        )
        if times:
            print(
                f"USB round trip, ms: median {statistics.median(times):.3f}, max {max(times):.3f}"
            )
    finally:
        if device:
            device.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--port", help="For example COM5 or /dev/ttyUSB1. Default is software only.")
    p.add_argument("--cases", type=Path, help="Override the saved request file for this mode")
    p.add_argument(
        "--mode",
        choices=["lstm", "pair", "hybrid"],
        default="lstm",
        help="pair = LC + HMM, hybrid = LSTM + LC + HMM",
    )
    p.add_argument("--filter", action="store_true", help="Enable the experimental Q90 sell veto")
    p.add_argument("--date", help="Choose a single delivery date YYYY-MM-DD")
    p.add_argument("--he", type=int, choices=(17, 18, 19, 20))
    args = p.parse_args()
    if args.filter and args.mode != "lstm":
        p.error("--filter only works with --mode lstm")
    default = "requests.json" if args.mode == "lstm" else "hybrid_requests.json"
    cases = [
        r
        for r in golden_cases(args.cases or ROOT / "results" / default, args.mode)
        if (not args.date or r["date"] == args.date) and (not args.he or r["he"] == args.he)
    ]
    if not cases:
        p.error("No matching observations")
    run(cases, args.port, args.filter)
