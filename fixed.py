"""Bit-accurate reference for the streamed hardware score and decision."""

import math
import random

SCALE = 1 << 10
MIN, MAX = -(1 << 17), (1 << 17) - 1
TAPS = 13  # 12 standardized inputs plus the intercept


def encode(v):
    if not math.isfinite(float(v)):
        raise ValueError("Non-finite input")
    q = int(round(float(v) * SCALE))
    if not MIN <= q <= MAX:
        raise OverflowError(f"{v} is outside the signed 18-bit format")
    return q


def decide(score, gate):
    if gate < 0:
        raise ValueError("Negative threshold")
    return 1 if score > gate else -1 if score < -gate else 0


def packed(xs, ws, gate):
    if len(xs) != TAPS or len(ws) != TAPS:
        raise ValueError("Invalid number of taps")
    if not all(MIN <= i <= MAX for i in [*xs, *ws]) or not 0 <= gate < 2**47:
        raise OverflowError("Invalid fixed-point input")
    score = sum(x * w for x, w in zip(xs, ws))
    if not -(2**47) <= score < 2**47:
        raise OverflowError("Accumulator overflow")
    action = decide(score, gate)
    # Two-bit bus codes: 01 buy, 10 sell, 00 flat.
    return [*xs, *ws, gate, score, {-1: 2, 0: 0, 1: 1}[action]]


def replay(features, coefficients, intercept, threshold):
    xs = [SCALE, *map(encode, features)]
    ws = [encode(intercept), *map(encode, coefficients)]
    row = packed(xs, ws, round(threshold * SCALE**2))
    return row[-2] / SCALE**2, row


def stress_vectors():
    # Compare strict inequalities, negative arithmetic, and extreme products.
    for q in (-2049, -2048, -2047, 0, 2047, 2048, 2049):
        yield packed([SCALE] + [0] * 12, [q] + [0] * 12, 2 * SCALE**2)
    for x, w in [(MIN, MIN), (MIN, MAX), (MAX, MAX)]:
        yield packed([x] * TAPS, [w] * TAPS, 2 * SCALE**2)
    rng = random.Random(918)
    for _ in range(1000):
        yield packed(
            [rng.randint(MIN, MAX) for _ in range(TAPS)],
            [rng.randint(MIN, MAX) for _ in range(TAPS)],
            rng.randrange(1 << 36),
        )


def write_vectors(path, rows):
    with path.open("w", encoding="ascii", newline="\n") as f:
        for row in rows:
            f.write(" ".join(map(str, row)) + "\n")
