"""Search over the concept language: constant refitting for proposals, and brute-force enumeration as the rival."""
from __future__ import annotations

import ast
import copy
import itertools
import random

from .concepts import accuracy, parse, truth


def refit(tree, data, limit=400):
    """Keep the proposal's structure; try other integers and its negation. Returns (errors, changes, tree), fewest first."""
    slots = [n for n in ast.walk(tree) if isinstance(n, ast.Constant) and type(n.value) is int]
    mods = {id(n.right) for n in ast.walk(tree) if isinstance(n, ast.BinOp) and isinstance(n.op, ast.Mod)}
    orig = [n.value for n in slots]
    options = [[v] + [c for c in (range(2, 6) if id(n) in mods else range(0, 8)) if c != v] for n, v in zip(slots, orig)]
    cand = sorted(itertools.product(*options), key=lambda c: sum(a != b for a, b in zip(c, orig)))[:limit]
    best = None
    for c in cand:
        for n, v in zip(slots, c):
            n.value = v
        wrong = sum(truth(tree, h) != y for h, y in data)
        for neg, e in ((0, wrong), (1, len(data) - wrong)):
            key = (e, sum(a != b for a, b in zip(c, orig)) + neg)
            if best is None or key < best[0]:
                t = copy.deepcopy(tree)
                best = (key, ast.UnaryOp(ast.Not(), t) if neg else t)
    for n, v in zip(slots, orig):
        n.value = v
    return best[0][0], best[0][1], best[1]


def simple_conditions(names):
    """(size, text) for every one-comparison condition the enumerator considers, smallest first."""
    obj = ["self", *names[1:]]
    atoms = [f"count({o})" for o in obj] + [f"since({o})" for o in obj] + ["step", "r0", "r1", "b"]
    out = [(1, f"last == {o}") for o in obj]
    out += [(2, f"{a} {c} {k}") for a in atoms for c in (">=", "<=", "==") for k in range(8)]
    out += [(3, f"{a} % {m} == {k}") for a in atoms for m in (2, 3, 4) for k in range(m)]
    out += [(3, f"{a} {c} {b}") for a, b in itertools.permutations(atoms, 2) for c in (">", "==")]
    out += [(4, f"{a} + {b} {c} {k}") for a, b in itertools.combinations(atoms, 2) for c in (">=", "<=", "==") for k in range(1, 8)]
    return out


def enumerate_fits(names, data, budget=None, pairs=True):
    """All simplest conditions that explain the data: singles by size, then conjunctions/disjunctions of two.
    `budget` caps how many candidates may be checked. Uses bitmasks, so the full space takes about a second."""
    full = (1 << len(data)) - 1
    want = sum(1 << i for i, (_, y) in enumerate(data) if y)
    S, used, masks = simple_conditions(names), 0, []
    fits, level = [], None
    for size, text in S:
        if budget is not None and used >= budget:
            return fits, used
        if level is not None and size > level:
            return fits, used
        t = parse(text, names)
        m = sum(1 << i for i, (h, _) in enumerate(data) if truth(t, h))
        used += 1
        if size <= 3 and m not in (0, full):
            masks.append((m, text))
        if m == want or m == full ^ want:
            level = size
            fits.append(text if m == want else f"not ({text})")
    if fits or not pairs:
        return fits, used
    masks += [(full ^ m, f"not ({t})") for m, t in masks]
    sup, sub = [x for x in masks if x[0] & want == want], [x for x in masks if x[0] & ~want == 0]
    for group, op, join in ((sup, "and", int.__and__), (sub, "or", int.__or__)):
        for (m1, t1), (m2, t2) in itertools.combinations(group, 2):
            used += 1
            if budget is not None and used >= budget:
                return fits, used
            if join(m1, m2) == want:
                fits.append(f"({t1}) {op} ({t2})")
                if len(fits) >= 2000:
                    return fits, used
    return fits, used


MENU = ["count(self) % 2 == {k}", "count({o}) >= {k}", "last == {o}", "since(self) >= {k}", "step % 3 == {k}", "count(self) < {k}"]


def menu_fits(names, data):
    """The six hand-written concept templates, with every object and constant."""
    out = []
    for t in MENU:
        c = dict.fromkeys(t.format(o=o, k=k) for o in names[1:] for k in range(8))
        ok = [x for x in c if all(truth(parse(x, names), h) == y for h, y in data)]
        out += ok
    return out


def vote(texts, names, data, rng: random.Random, k=25):
    """Balanced accuracy of a majority vote over up to k explanations (chance level if there are none)."""
    if not texts:
        return .5
    T = [parse(t, names) if isinstance(t, str) else t for t in (rng.sample(texts, k) if len(texts) > k else texts)]
    hit = {True: [], False: []}
    for h, y in data:
        v = sum(truth(t, h) for t in T) / len(T)
        hit[y].append(.5 if v == .5 else float((v > .5) == y))
    return sum(sum(v) / len(v) for v in hit.values() if v) / sum(bool(v) for v in hit.values())


__all__ = ["accuracy", "refit", "enumerate_fits", "menu_fits", "vote"]
