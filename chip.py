"""Bit-exact, standard-library reference for the Tang Nano 9K LSTM datapath."""

import math
from pathlib import Path

T, F, H = 7, 12, 4
Q = 1 << 12
TARGET_SCALE = 32
RAW_PER_CAD = Q * Q // TARGET_SCALE
WORDS = 364
ORDER = (0, 1, 2, 3)  # PyTorch gate order i, f, g, o
ACTIONS = ("PASS", "BID", "OFFER")


def quantize(x):
    if not math.isfinite(x):
        raise ValueError("Nonfinite LSTM operand")
    value = round(x * Q)
    if not -32768 <= value <= 32767:
        raise OverflowError("Signed Q12 operand out of range")
    return value


def table():
    """Two 512-entry positive half-tables, at multiples of 1/64."""
    for fn in (lambda x: 1 / (1 + math.exp(-x)), math.tanh):
        for i in range(512):
            yield round(fn(i / 64) * Q)


ROM = tuple(table())


def activation(raw, tanh):
    index = min(511, (abs(raw) + (1 << 17)) >> 18)
    value = ROM[512 * tanh + index]
    return value if raw >= 0 else (-value if tanh else Q - value)


def encode_request(sequence, state, threshold, veto):
    """Flatten a normalized window and PyTorch state into 364 signed words."""
    if len(sequence) != T or any(len(step) != F for step in sequence):
        raise ValueError("Expected seven rows of twelve inputs")
    if not 0 <= threshold < 128:
        raise ValueError("Invalid threshold")
    values = [float(v) for step in sequence for v in step]
    for cell in range(H):
        for gate in ORDER:
            i = gate * H + cell
            values += state["lstm.weight_ih_l0"][i] + state["lstm.weight_hh_l0"][i]
            values.append(state["lstm.bias_ih_l0"][i] + state["lstm.bias_hh_l0"][i])
    values += state["head.weight"][0] + state["head.bias"]
    if len(values) != 361:
        raise ValueError("Unexpected parameter layout")
    words = [quantize(v) for v in values]
    gate = round(threshold * RAW_PER_CAD)
    lo = gate & 0xFFFF
    return words + [lo - 65536 if lo >= 32768 else lo, gate >> 16, int(bool(veto))]


def action(raw, gate, veto):
    if raw > gate:
        return 1
    if raw < -gate and not veto:
        return 2
    return 0


def infer(words):
    """Return the unrounded signed head sum and the final, risk-checked action."""
    if len(words) != WORDS or any(not -32768 <= w <= 32767 for w in words):
        raise ValueError("Expected 364 signed 16-bit words")
    h, c = [0] * H, [0] * H
    for step in range(T):
        xh = list(words[step * F : (step + 1) * F]) + h + [Q]
        nxt = []
        for j in range(H):
            gates = []
            for k in ORDER:
                start = 84 + (j * 4 + k) * 17
                raw = sum(x * w for x, w in zip(xh, words[start : start + 17]))
                gates.append(activation(raw, k == 2))
            i, f, g, o = gates
            c[j] = (f * c[j] + i * g) >> 12
            nxt.append((o * activation(c[j] * Q, True)) >> 12)
        h = nxt
    raw = sum(x * w for x, w in zip(h + [Q], words[356:361]))
    gate = (words[361] & 65535) | ((words[362] & 65535) << 16)
    return raw, action(raw, gate, words[363] != 0)


def write_rom(path):
    Path(path).write_text("".join(f"{v:04x}\n" for v in ROM), encoding="ascii")


if __name__ == "__main__":
    write_rom(Path(__file__).resolve().parent / "hardware/rtl/activation.hex")
