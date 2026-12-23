"""E4a (CPU): can short logs identify a hidden, persistent state well enough to transfer? (Astra's falsifier)

Every entity has one hidden bit. An event `op i j` sets bit i to table_op[2*z_i + z_j]; three unknown tables, never
shown. Evidence: 16 six-event histories on TWO entities, each revealing only the final bit of entity 0. Test: FIVE
entities, pairs of histories that share their last three events but end differently, so anything that looks only at
the recent past scores 50%. The solver keeps every table triple that explains the evidence and takes a majority vote.
Bar set by Astra: mean >= 0.80 with >= 90 of 100 complete seeds. Pilot seeds 0-99, replication seeds 100-199.
"""
import itertools
import random

TRIPLES = [t for t in itertools.product(range(16), repeat=3) if any(x & 1 for x in t) and any(not x & 8 for x in t)]


def final(tables, events, n):
    z = [0] * n
    for op, i, j in events:
        z[i] = tables[op] >> (2 * z[i] + z[j]) & 1
    return z[0]


def events(rng, n, k):
    out = []
    for _ in range(k):
        op = rng.randrange(3)
        out.append((op, *rng.sample(range(n), 2)))
    return out


def run(seed):
    rng = random.Random(seed)
    truth = rng.choice(TRIPLES)
    logs = [events(rng, 2, 6) for _ in range(16)]
    alive = [t for t in TRIPLES if all(final(t, e, 2) == final(truth, e, 2) for e in logs)]
    pairs = []
    for _ in range(256):
        tail = events(rng, 5, 3)
        a, b = events(rng, 5, 9) + tail, events(rng, 5, 9) + tail
        if final(truth, a, 5) != final(truth, b, 5):
            pairs.append((a, b))
        if len(pairs) == 16:
            break
    score = 0
    for e in (x for p in pairs for x in p):
        v = sum(final(t, e, 5) for t in alive) / len(alive)
        score += .5 if v == .5 else (v > .5) == final(truth, e, 5)
    return len(pairs) == 16, score / max(1, 2 * len(pairs)), len(alive)


if __name__ == "__main__":
    print(f"{len(TRIPLES)} table triples")
    for lo in (0, 100):
        R = [run(s) for s in range(lo, lo + 100)]
        full = [r for r in R if r[0]]
        acc = sum(r[1] for r in full) / len(full)
        print(f"seeds {lo}-{lo + 99}: complete {len(full)}, accuracy {acc:.3f} (suffix-only ceiling 0.500), "
              f"mean surviving triples {sum(r[2] for r in full) / len(full):.1f} -> {'PASS' if acc >= .8 and len(full) >= 90 else 'FAIL'}")
