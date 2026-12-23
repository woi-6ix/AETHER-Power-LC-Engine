"""Integer reference for the extended Tang Nano 9K frame. No numerical packages needed."""

import math
from pathlib import Path

from chip import RAW_PER_CAD, WORDS, action, infer

K, WIDTH, CAP = 7, 8, 64
P = 1 << 14
X = 1 << 11
PRICE = 1 << 4
HEADER = WORDS + 8 + WIDTH
TOTAL = HEADER + CAP * (WIDTH + 1)
PER_CAD = 3 * RAW_PER_CAD
PAIR_PER_CAD = 2 * RAW_PER_CAD
_VALUES = tuple(round(math.log1p(i / 64) * 16384) for i in range(1025))
LOG = tuple((v << 8) | (_VALUES[i + 1] - v) for i, v in enumerate(_VALUES[:-1]))


def distance_term(difference):
    # Packed Q14 base and 8-bit step. Interpolate with five fractional index bits.
    entry = LOG[abs(difference) >> 5]
    return (entry >> 8) + (((entry & 255) * (abs(difference) & 31) + 16) >> 5)


def quantize_price(v):
    q = round(float(v) * PRICE)
    if not -32768 <= q <= 32767:
        raise OverflowError("Spread outside signed Q4 hardware range")
    return q


def encode(words, train, query, outcomes, prior, transitions, evidence, means):
    def prob(x):
        if not 0 <= x <= 1:
            raise ValueError("Invalid probability")
        return round(float(x) * P)

    def features(row):
        if len(row) != WIDTH or any(not -6 <= x <= 6 for x in row):
            raise ValueError("Expected eight clipped features")
        return [round(float(x) * X) for x in row]

    n = len(train)
    if not K <= n <= CAP or n != len(outcomes) or len(words) != WORDS:
        raise ValueError("Invalid hybrid payload length")
    result = list(words[:-1]) + [0, n, -1 if prior is None else prob(prior)]
    result.extend(max(1, min(P - 1, prob(t))) for t in transitions)
    result.extend(map(prob, evidence))
    result.extend(map(quantize_price, means))
    result.extend(features(query))
    if len(result) != HEADER:
        raise ValueError("Bad HMM parameter count")
    for row, y in zip(train, outcomes):
        result.extend(features(row))
        result.append(quantize_price(y))
    return result + [0] * (TOTAL - len(result))


def components(words):
    if len(words) != TOTAL or any(not -32768 <= w <= 32767 for w in words):
        raise ValueError("Expected 956 signed 16-bit words")
    n, p, a, b, prev, curr, low, high = words[WORDS : WORDS + 8]
    if not (
        K <= n <= CAP
        and -1 <= p <= P
        and 0 < a < P
        and 0 < b < P
        and 0 <= prev <= P
        and 0 <= curr <= P
        and words[363] in (0, 1)
    ):
        raise ValueError("Invalid hybrid parameters")
    for e in (prev, curr):
        prior = P // 2 if p == -1 else ((P - p) * a + p * b) // P
        num = prior * e
        p = (num * P) // (num + (P - prior) * (P - e))
    hmm = (P - p) * low + p * high  # Q18
    query = words[HEADER - WIDTH : HEADER]
    candidates = []
    for i in range(n):
        j = HEADER + i * (WIDTH + 1)
        row = words[j : j + WIDTH]
        if any(abs(x) > 6 * X for x in row + query):
            raise ValueError("Invalid LC operand")
        distance = sum(distance_term(x - y) for x, y in zip(query, row))
        candidates.append((distance, i, words[j + WIDTH]))
    nearest = sorted(candidates)[:K]  # stable oldest-first tie break by index
    lc = sorted(y for _, _, y in nearest)[K // 2]
    return lc, p, hmm


def pair_only(words):
    if len(words) != TOTAL:
        raise ValueError("Expected extended frame")
    return words[:363] + [1] + words[364:]


def hybrid_infer(words):
    lc, _, hmm = components(words)
    pair = words[363] == 1
    raw = 0 if pair else infer(words[:WORDS])[0]
    total = raw + (lc << 15) + (hmm << 1)
    gate = (words[361] & 65535) | ((words[362] & 65535) << 16)
    return total, action(total, (2 if pair else 3) * gate, False)


if __name__ == "__main__":
    target = Path(__file__).resolve().parent / "hardware/rtl/log1p.hex"
    target.write_text("".join(f"{v:06x}\n" for v in LOG), encoding="ascii")
