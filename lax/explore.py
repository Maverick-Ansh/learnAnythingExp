"""Exploration under a step budget, and the bounded symbolic fitter every Architect is compared with.

The fitter knows the clause language but NOT the roles, their count or the three families. Per tile it
considers two-branch programs `if guard -> effect; else -> effect`, keeps those that replay every logged
activation, and samples a committee weighted by simplicity. Nothing here reads the hidden World.
"""
from __future__ import annotations

import math
import random
from collections import Counter, deque
from functools import lru_cache
from itertools import permutations

from .gridworld import CAP, SWM, initial, move, predict, tile_plan

BUDGET, CALIBRATION = 32, 6
_CH = [(0, ">=", 1), (0, ">=", 2), (1, ">=", 1), (1, ">=", 2)]
GUARDS = ([()] + [(x,) for x in _CH] + [((2, "==", 1),), ((2, "==", 0),), ((3, ">=", 1),)]
          + [(a, b) for a in _CH[:2] for b in _CH[2:]]
          + [(g, c) for g in ((2, "==", 1), (3, ">=", 1)) for c in _CH])
OPTIONS = {0: [None, ("+", 1), ("+", -1), ("+", -2), ("=", 0)], 1: [None, ("+", 1), ("+", -1), ("+", -2), ("=", 0)],
           2: [None, ("^", 1)], 3: [None, ("=", 2), ("=", 3)], 4: [None, ("=", 1), ("=", 2)]}
COST = {None: 0.0, ("+", 1): 1.0, ("+", -1): 1.3, ("+", -2): 2.0, ("=", 0): 1.8, ("^", 1): 1.3, ("=", 2): 2.0,
        ("=", 3): 2.5, ("=", 1): 1.5}
# What an unseen branch might do, as a generic prior over effects.
PRIOR = [((), 6), (((0, "+", 1),), 3), (((1, "+", 1),), 3), (((2, "^", 1),), 3), (((4, "=", 1),), 4), (((4, "=", 2),), 2),
         (((0, "+", -1), (1, "+", 1)), 2), (((1, "+", -1), (0, "+", 1)), 2), (((0, "=", 0), (1, "=", 0)), 1)]


def _apply(i, opt, pre):
    if opt is None:
        return max(0, pre[i] - 1) if i == 3 else pre[i]
    k, v = opt
    x = v if k == "=" else pre[i] + v if k == "+" else 1 - pre[i]
    return min(max(x, 0), CAP[i])


def _effect(rows):
    """Cheapest write per field that explains every (pre, post) row, or None. Fields are independent."""
    writes, cost = [], 0.0
    for i in range(5):
        fits = [o for o in OPTIONS[i] if all(_apply(i, o, a) == b[i] for a, b in rows)]
        if not fits:
            return None
        o = min(fits, key=COST.get)
        cost += COST[o]
        if o:
            writes.append((i, *o))
    return tuple(writes), cost


def _holds(g, f):
    return all(f[i] >= v if c == ">=" else f[i] == v for i, c, v in g)


@lru_cache(maxsize=200_000)
def tile_hypotheses(rows: frozenset):
    """[(cost, guard, then_effect or None, else_effect or None)]; None marks a branch with no evidence."""
    out = []
    for g in GUARDS:
        yes, no = [r for r in rows if _holds(g, r[0])], [r for r in rows if not _holds(g, r[0])]
        a = _effect(yes) if yes else None
        b = _effect(no) if no else None
        if (yes and a is None) or (no and b is None):
            continue
        out.append((1.2 * len(g) + (a[1] if a else 1) + (b[1] if b else 1), g, a and a[0], b and b[0]))
    return sorted(out, key=lambda h: h[0])


class Memory:
    """Logged experience. A model is only ever fitted to this."""

    def __init__(self, layout):
        self.layout, self.log = layout, []
        self._ops, self._seen = list(permutations(range(6))), 0

    def add(self, s, a, u):
        self.log.append((s, a, u))

    def ops_options(self):
        """Action maps consistent with the log; remaining ambiguity is kept. Each new entry filters the survivors."""
        for s, a, u in self.log[self._seen:]:
            quiet = (*s[1:4], max(0, s[4] - 1), s[5])
            must_act = u[1:] != quiet
            if must_act and s[0] not in self.layout.tiles:
                self._ops = []
            to = [move(self.layout, s[0], op) if op < 4 else s[0] for op in range(6)]
            self._ops = [m for m in self._ops if to[m[a]] == u[0] and (m[a] == 4 or not must_act)]
        self._seen = len(self.log)
        return self._ops

    def rows(self, tile, activate_id):
        return frozenset((s[1:], u[1:]) for s, a, u in self.log if a == activate_id and s[0] == self.layout.tiles[tile])


def _clauses(tile, g, a, b):
    out = [(tile, g, a)] if g else [(tile, (), a)]
    return out + ([(tile, (), b)] if g and b else [])


def fit(mem: Memory, rng: random.Random, sample: bool) -> SWM:
    """MAP model (sample=False; unseen branches do nothing) or one posterior sample (unseen branches guessed)."""
    maps = mem.ops_options() or [tuple(range(6))]
    ops = rng.choice(maps) if sample else maps[0]
    clauses = []
    for tile in range(6):
        H = tile_hypotheses(mem.rows(tile, ops.index(4)))
        if not H:
            continue
        if sample:
            _, g, a, b = rng.choices(H, [math.exp(-h[0] / 1.5) for h in H])[0]
            guess = lambda: rng.choices([e for e, _ in PRIOR], [w for _, w in PRIOR])[0]
            a, b = guess() if a is None else a, guess() if b is None else b
        else:
            _, g, a, b = H[0]
        clauses += _clauses(tile, g, a or (), b or ())
    return SWM(tuple(ops), tuple(clauses))


def route(layout, ops, p, goal):
    """Shortest action list from p to goal under a believed action map."""
    prev, q = {p: None}, deque([p])
    while q:
        x = q.popleft()
        if x == goal:
            path = []
            while prev[x]:
                x, a = prev[x]
                path.append(a)
            return path[::-1]
        for a in range(6):
            if ops[a] < 4:
                y = move(layout, x, ops[a])
                if y not in prev:
                    prev[y] = (x, a)
                    q.append(y)
    return None


def candidates(layout, ops, s, left):
    act = ops.index(4)
    seqs = [(a,) for a in range(6)]
    for cell in layout.tiles:
        path = route(layout, ops, s[0], cell)
        if path is not None:
            for reps in (1, 2):
                q = tuple(path) + (act,) * reps
                if len(q) <= min(left, 9):
                    seqs.append(q)
    return list(dict.fromkeys(seqs))[:24]


def explore(step, layout, strategy: str, rng: random.Random, budget: int = BUDGET, committee: int = 8, marks=()):
    """Spend `budget` real steps (a reset costs one). Returns (Memory, {mark: log length}, fallback rate).

    "seek": until success has been seen once, half of the decisions try to WIN under one sampled model and follow that
    plan while reality agrees with it; the rest is "disagree". "seek_on" keeps doing so after the first success.
    "seek_lib" and "prove" replace the fitter's sampled model by the rule library (see lax.certify.aim).
    """
    mem, s, used, cut, fallback, asked = Memory(layout), initial(layout), 0, {}, 0, 0
    trip, seen = [], False  # trip = [(action, state the sampled model expects next)]
    first = list(range(6))
    rng.shuffle(first)
    while used < budget:
        if used in marks:
            cut.setdefault(used, len(mem.log))
        if s[5]:
            s, used, trip = initial(layout), used + 1, []
            continue
        if strategy in ("seek", "seek_on") and not trip and used >= CALIBRATION and not (seen and strategy == "seek") and rng.random() < .5:
            m, x = fit(mem, rng, sample=True), s
            for b in tile_plan(m, layout, s, min(16, budget - used)) or ():
                x = predict(m, layout, x, b)
                trip.append((b, x))
        if strategy in ("seek_lib", "prove") and not trip and used >= CALIBRATION and rng.random() < .5:
            from .certify import aim
            m, x = (r := aim(strategy, mem, layout, s, rng, min(16, budget - used)))[0], s
            for b in r[1]:
                x = predict(m, layout, x, b)
                trip.append((b, x))
        if used < CALIBRATION and first:
            a = first.pop()
        elif trip:
            a = trip[0][0]
        elif strategy == "random":
            a = rng.randrange(6)
        else:
            base = fit(mem, rng, sample=False)
            tried = Counter(layout.tile_at(x[0]) for x, b, _ in mem.log if b == base.ops.index(4))
            C, plan = candidates(layout, base.ops, s, budget - used), None
            if strategy != "coverage":
                asked += 1
                M = [fit(mem, rng, sample=True) for _ in range(committee)]
                scored = []
                for u in C:
                    traces = Counter()
                    for m in M:
                        x, tr = s, []
                        for b in u:
                            x = predict(m, layout, x, b)
                            tr.append(x)
                        traces[tuple(tr)] += 1
                    H = -sum(n / committee * math.log(n / committee) for n in traces.values())
                    scored.append(H / len(u))
                if strategy == "scrambled":
                    rng.shuffle(scored)
                best = max(scored)
                if best > 1e-9:
                    plan = rng.choice([u for u, v in zip(C, scored) if v == best])
                else:
                    fallback += 1
            if plan is None:  # coverage: nearest among the least-activated tiles
                opts = [(tried[layout.tile_at(c)], len(r), rng.random(), tuple(r) + (base.ops.index(4),))
                        for c in layout.tiles if (r := route(layout, base.ops, s[0], c)) is not None]
                plan = min(opts)[3] if opts else (rng.randrange(6),)
            a = plan[0]
        u = step(s, a)
        mem.add(s, a, u)
        trip = trip[1:] if trip and trip[0] == (a, u) else []
        seen = seen or u[5] == 1
        s, used = u, used + 1
    cut[budget] = len(mem.log)
    return mem, cut, fallback / max(1, asked)
