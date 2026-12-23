"""Prove a plan against EVERY world model that fits the evidence, not just the best one.

A hypothesis space is, per tile, all library programs that replay the log, with their training frequency as weight.
`mass` follows a plan through that whole space at once: when a tile is first used, its programs are grouped by what
they would do, and each group is followed separately. Nothing is sampled, so win mass 1 is a proof that the plan wins
in every combination of surviving programs. It transfers to the real world only if the true programs are in the space.
"""
from __future__ import annotations

from collections import Counter
from functools import lru_cache

from .explore import fit
from .gridworld import SWM, Layout, predict, tile_plan
from .library import build, explains, tile_programs, training_worlds

_CELL = Layout(frozenset(), (0,), 0)


@lru_cache(maxsize=400_000)
def outcome(prog: tuple, f: tuple) -> tuple:
    """(r0, r1, b, t, y) after activating a tile that runs `prog`."""
    return predict(SWM((0, 1, 2, 3, 4, 5), tuple((0, t, w) for t, w in prog)), _CELL, (0, *f), 4)[1:]


@lru_cache(maxsize=4)
def programs(families: str = "IL") -> Counter:
    """Tile programs of training worlds. `families="I"` leaves out everything only latch worlds contain."""
    if families == "IL":
        return build()[0]
    return Counter(p for i, w in enumerate(training_worlds()) if "IL"[i % 2] in families for p in tile_programs(w.oracle()))


def space(mem, families: str = "IL"):
    """(action map, [per tile ((program, weight), ...)]), or None if something is left open or cannot be explained."""
    maps = mem.ops_options()
    if len(maps) != 1:
        return None
    H = [tuple((p, n) for p, n in programs(families).items() if explains(p, mem.rows(i, maps[0].index(4)))) for i in range(6)]
    return (tuple(maps[0]), H) if all(H) else None


def sample(ops, H, rng) -> SWM:
    return SWM(ops, tuple((i, t, w) for i, h in enumerate(H) for t, w in rng.choices([p for p, _ in h], [n for _, n in h])[0]))


def top(ops, H) -> SWM:
    return SWM(ops, tuple((i, t, w) for i, h in enumerate(H) for t, w in max(h, key=lambda x: x[1])[0]))


def stops(m: SWM, layout: Layout, s: tuple, plan) -> tuple:
    """The plan as (tile, moves made before activating it). Movement does not depend on the tile programs."""
    out, d = [], 0
    for a in plan:
        if a == m.ops.index(4) and s[0] in layout.tiles:
            out.append((layout.tiles.index(s[0]), d))
            d = 0
        else:
            d += 1
        s = (predict(m, layout, (s[0], 0, 0, 0, 0, 0), a)[0], 0, 0, 0, 0, 0)
    return tuple(out)


def mass(H, f: tuple, route: tuple) -> tuple:
    """(share of the space in which the route wins, share in which it loses)."""
    if f[4] or not route:
        return float(f[4] == 1), float(f[4] == 2)
    (i, d), rest = route[0], route[1:]
    f, groups = (*f[:3], max(0, f[3] - d), 0), {}
    for p, n in H[i]:
        groups.setdefault(outcome(p, f), []).append((p, n))
    total, win, lose = sum(n for _, n in H[i]), 0.0, 0.0
    for u, g in groups.items():
        a, b = mass([*H[:i], tuple(g), *H[i + 1:]], u, rest)
        k = sum(n for _, n in g) / total
        win, lose = win + k * a, lose + k * b
    return win, lose


def best(ops, H, layout, s, rng, steps=16, draws=60):
    """(win mass, lose mass, plan) of the best plan among those that win in at least one of `draws` sampled models."""
    plans = {tuple(p): m for m in [top(ops, H), *(sample(ops, H, rng) for _ in range(draws))] if (p := tile_plan(m, layout, s, steps))}
    scored = [(*mass(H, s[1:], stops(m, layout, s, p)), p) for p, m in plans.items()]
    return max(scored, key=lambda x: (round(x[0], 9), -x[1], -len(x[2]), x[2]), default=(0.0, 0.0, None))


def aim(strategy: str, mem, layout, s, rng, steps, draws=12):
    """(model, plan) to try out while exploring. seek_lib: win under ONE model drawn from the space.
    prove: the plan closest to being proved but not yet proved. Following it runs into whatever a surviving model
    says could break it, so the failed proof picks the experiment. Empty plan if there is nothing left to settle."""
    sp = space(mem)
    if sp is None:
        m = fit(mem, rng, sample=True)
        return m, tile_plan(m, layout, s, steps) or ()
    if strategy == "seek_lib":
        m = sample(*sp, rng)
        return m, tile_plan(m, layout, s, steps) or ()
    plans = {tuple(p): m for m in [top(*sp), *(sample(*sp, rng) for _ in range(draws))] if (p := tile_plan(m, layout, s, steps))}
    open_ = [(w, -len(p), p) for p, m in plans.items() if (w := mass(sp[1], s[1:], stops(m, layout, s, p))[0]) < 1 - 1e-9]
    if not open_:
        return top(*sp), ()
    p = max(open_)[2]
    return plans[p], p
