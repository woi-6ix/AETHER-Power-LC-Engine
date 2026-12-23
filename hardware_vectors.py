"""All saved blends plus faults, full-size pools, tie and boundary cases for Icarus."""

import random

from board import golden_cases, packet, reply
from hybrid_chip import TOTAL, P, components, hybrid_infer, pair_only


def stress():
    rng = random.Random(918)
    for i in range(40):
        n = [7, 8, 64, rng.randint(7, 64)][i % 4]
        values = [rng.randint(-32768, 32767) for _ in range(361)] + [0, 16, 0]
        params = [
            n,
            [-1, 0, P, rng.randrange(P)][i % 4],
            rng.randint(1, P - 1),
            rng.randint(1, P - 1),
            [P, 0, rng.randrange(P)][i % 3],
            [0, P, rng.randrange(P)][(i // 3) % 3],
            rng.randint(-32768, 32767),
            rng.randint(-32768, 32767),
        ]
        values.extend(params)
        values.extend([12288] * 8)
        for j in range(n):
            values.extend(
                [-12288] * 8 if j == 0 else [rng.randint(-12288, 12288) for _ in range(8)]
            )
            values.append(rng.randint(-32768, 32767))
        yield values + [0] * (TOTAL - len(values))
    # Equal distances force oldest-first ties. Last row would change the median.
    for v in (-33, -32, -31, 0, 31, 32, 33):
        words = [0] * 360 + [v * 8, 0, 16, 0, 8, -1, 1, P - 1, 8192, 8192, v, v] + [0] * 8
        for y in [v - 1, v - 1, v - 1, v, v + 1, v + 1, v + 1, v - 1]:
            words.extend([0] * 8 + [y])
        yield words + [0] * (TOTAL - len(words))


def prepare_hybrid(root):
    cases = golden_cases(root / "results/hybrid_requests.json", "hybrid")
    vectors = [c["words"] for c in cases] + list(stress())
    with (root / "build/hybrid.txt").open("w", encoding="ascii") as out:
        for words in vectors:
            for w in [pair_only(words), words]:
                print(*hybrid_infer(w), *components(w), *w, file=out)
    # A valid CRC on a bad count must be rejected. Alternate pair and full modes.
    with (root / "build/extended.hex").open("w", encoding="ascii") as out:
        bad = vectors[0].copy()
        bad[364] = 6
        frames = [packet(bad, 99)]
        for i, words in enumerate([pair_only(vectors[0]), vectors[-1]]):
            tag = 110 + i
            frames.append(packet(words, tag) + reply(tag, *hybrid_infer(words)))
        for frame in frames:
            for byte in frame:
                print(f"{byte:02x}", file=out)
    print(f"Prepared {len(vectors)} vectors for each extended mode.", flush=True)
