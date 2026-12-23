"""E4b rival 2 (CPU): a wider generic search on the exact E4b worlds. Added before any LLM result was seen.

The registered rival stops at two atoms, which makes the deep tier unreachable for it by construction. A fair reader
would ask for more, so this one covers, smallest first and stopping at the first size that explains the log:
  1. everything in the registered enumerator            2. sums of two atoms modulo 2-4
  3. linear thresholds on up to three atoms, coefficients in {-2,-1,1,2} (threshold = midpoint of the gap)
  4. and/or of ANY two comparisons, including atom against atom
Explanations of one size vote. No knowledge of the hidden kinds is used, though the author knew them.
"""
import itertools
import json
import multiprocessing as mp
import os
import random

import numpy as np

from experiments.e4b_invent import boot
from lax.concept_search import enumerate_fits, simple_conditions, vote
from lax.concepts import KINDS, parse, rows, sample, truth, value


def wide(names, data):
    fits, _ = enumerate_fits(names, data)
    if fits:
        return fits
    obj = ["self", *names[1:]]
    atoms = [f"count({o})" for o in obj] + [f"since({o})" for o in obj] + ["step", "r0", "r1", "b"]
    y = np.array([v for _, v in data])
    A = np.array([[value(parse(a, names), h) for a in atoms] for h, _ in data])
    for i, j in itertools.combinations(range(len(atoms)), 2):
        for m in (2, 3, 4):
            v = (A[:, i] + A[:, j]) % m
            for k in range(m):
                if ((v == k) == y).all():
                    fits.append(f"({atoms[i]} + {atoms[j]}) % {m} == {k}")
                elif ((v != k) == y).all():
                    fits.append(f"({atoms[i]} + {atoms[j]}) % {m} != {k}")
    if fits:
        return fits
    for n in (2, 3):
        for ix in itertools.combinations(range(len(atoms)), n):
            C = np.array(list(itertools.product((-2, -1, 1, 2), repeat=n)))
            V = A[:, ix] @ C.T
            lo, hi = V[y].min(0), V[~y].max(0)
            for c, a, b in zip(C[lo > hi], lo[lo > hi], hi[lo > hi]):
                fits.append(" + ".join(f"{k} * {atoms[i]}" for k, i in zip(c, ix)).replace("+ -", "- ") + f" >= {(a + b + 1) // 2}")
        if fits:
            return [f for f in fits if abs(int(f.split()[-1])) <= 99]
    full, want = (1 << len(data)) - 1, sum(1 << i for i, v in enumerate(y) if v)
    M = {}
    for size, t in simple_conditions(names):
        tree = parse(t, names)
        m = sum(1 << i for i, (h, _) in enumerate(data) if truth(tree, h))
        if m not in (0, full):
            M.setdefault(m, t)
            M.setdefault(full ^ m, f"not ({t})")
    for group, op, f in (([x for x in M if x & want == want], "and", int.__and__), ([x for x in M if x & ~want == 0], "or", int.__or__)):
        fits += [f"({M[a]}) {op} ({M[b]})" for a, b in itertools.combinations(group, 2) if f(a, b) == want][:1000]
    return fits


def one(job):
    kind, i = job
    rng = random.Random(f"e4b-llm-{kind}-{i}")
    w, log = sample(rng, kind, 80)
    d, t = rows(log), rows(w.play(rng, 400))
    F = wide(w.names, d)
    return {"id": f"{kind}-{i}", "kind": kind, "tier": w.tier, "fits": len(F), "acc": vote(F, w.names, t, random.Random(0)),
            "enum": vote(enumerate_fits(w.names, d)[0], w.names, t, random.Random(0))}


if __name__ == "__main__":
    jobs = [(k, i) for k, (tier, _) in KINDS.items() for i in range(12 if tier == "deep" else 4)]
    with mp.Pool(4) as pool:
        R = pool.map(one, jobs, chunksize=1)
    os.makedirs("results/e4b", exist_ok=True)
    json.dump(R, open("results/e4b/wide.json", "w"), indent=1)
    for tier in ("menu", "enum", "deep"):
        Q = [r for r in R if r["tier"] == tier]
        print(tier, len(Q), "wide solved", boot([float(r["acc"] >= .98) for r in Q]), f"acc {sum(r['acc'] for r in Q) / len(Q):.3f}",
              "| registered enum solved", boot([float(r["enum"] >= .98) for r in Q]))
    for k in KINDS:
        Q = [r for r in R if r["kind"] == k]
        print(f"   {k:12s} wide {sum(r['acc'] >= .98 for r in Q)}/{len(Q)}  no explanation {sum(r['fits'] == 0 for r in Q)}")
