"""Symbolic baseline with the SAME training knowledge as the trained Architect: a library of tile programs.

Count every per-tile program in the true models of training worlds. For a new world, keep the library entries
that replay a tile's evidence and weight them by training frequency. No gradient, no language model.
`joint=True` also uses how often programs occur together, by drawing whole training worlds as templates and
matching their six programs to the six tiles.
"""
from __future__ import annotations

import os
import random
from collections import Counter
from functools import lru_cache
from itertools import permutations

from .explore import Memory
from .gridworld import SWM, Layout, predict, sample_world


def tile_programs(m: SWM) -> tuple:
    return tuple(tuple((t, w) for i, t, w in m.clauses if i == tile) for tile in range(6))


@lru_cache(maxsize=4)
def training_worlds(n: int = 2400, seed: int = 0) -> tuple:
    rng = random.Random(f"library-{seed}")
    return tuple(sample_world(rng, "IL"[i % 2], "train") for i in range(n))


@lru_cache(maxsize=4)
def build(n: int = int(os.environ.get("LAE_LIBRARY_N", 2400)), seed: int = 0):
    """Tile-program counts and whole-world templates from `n` TRAIN-split worlds (families I and L)."""
    worlds = [tuple(sorted(tile_programs(w.oracle()), key=repr)) for w in training_worlds(n, seed)]
    return Counter(p for w in worlds for p in w), Counter(worlds)


_CELL = Layout(frozenset(), (0,), 0)


@lru_cache(maxsize=400_000)
def explains(prog: tuple, rows: frozenset) -> bool:
    m = SWM((0, 1, 2, 3, 4, 5), tuple((0, t, w) for t, w in prog))
    return all(predict(m, _CELL, (0, *pre), 4) == (0, *post) for pre, post in rows)


def committee(mem: Memory, rng: random.Random, k: int = 9, joint: bool = True) -> list:
    """Up to k models, most probable first. Empty if the library cannot explain the log."""
    counts, templates = build()
    ops = tuple((mem.ops_options() or [tuple(range(6))])[0])
    rows = [mem.rows(i, ops.index(4)) for i in range(6)]

    def model(progs):
        return SWM(ops, tuple((i, t, w) for i, p in enumerate(progs) for t, w in p))
    if joint:
        post = Counter()
        for w, n in templates.items():
            fits = [[j for j in range(6) if explains(w[j], rows[i])] for i in range(6)]
            if not all(fits):
                continue
            hits = [p for p in permutations(range(6)) if all(p[i] in fits[i] for i in range(6))]
            for p in hits:
                post[tuple(w[j] for j in p)] += n / 720
        return [model(p) for p, _ in post.most_common(k)]
    choices = []
    for r in rows:
        c = [(p, n) for p, n in counts.items() if explains(p, r)]
        if not c:
            return []
        choices.append(sorted(c, key=lambda x: -x[1]))
    out = [model([c[0][0] for c in choices])]
    for _ in range(20 * k):
        m = model([rng.choices([p for p, _ in c], [n for _, n in c])[0] for c in choices])
        if m not in out:
            out.append(m)
        if len(out) == k:
            break
    return out
