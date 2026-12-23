"""Freeze the evaluation worlds for E3. Generates worlds only; scores nothing.

A world is admitted if its meaning (what its tiles do) differs from every training world used by the Architect or
the rule library, and from every world already admitted, development first.
"""
import json
import multiprocessing as mp
import os

from lax.library import training_worlds
from lax.rewards import manifest, meaning

if __name__ == "__main__":
    with mp.Pool(4) as pool:
        seen = set(pool.map(meaning, [f"train/{f}/{i}" for i in range(1200) for f in "IL"], chunksize=50))
    n0 = len(seen)
    seen |= {w.meaning() for w in training_worlds()}
    print(f"training meanings: {n0} Architect, {len(seen)} with the library")
    os.makedirs("results/e3", exist_ok=True)
    for split, n in (("dev", 24), ("held_combo", 40), ("held_family", 60)):
        keys = manifest(split, n, seen)
        seen |= {meaning(k) for k in keys}
        json.dump(keys, open(f"results/e3/manifest_{split}.json", "w"))
        print(split, len(keys), "worlds; last ids", keys[n - 1], keys[-1])
