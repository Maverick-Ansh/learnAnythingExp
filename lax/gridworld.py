"""Level 1 sandbox: a 6x6 grid of unfamiliar objects with hidden interaction rules.

State is (p, r0, r1, b, t, y): cell, two counters 0-2, a bit, a timer 0-3, and y = 0 running / 1 win / 2 loss.
Six opaque actions map to north, south, east, west, activate, wait. Only `activate` triggers the tile
underfoot. Six tile types get nonsense names and hidden roles. Families differ in what winning needs:
  I (inventory) both counters      L (latch) the bit and one counter      T (timed, HELD OUT) an armed timer
"""
from __future__ import annotations

import hashlib
import heapq
import json
import random
from collections import deque
from dataclasses import dataclass

SIZE, CELLS = 6, 36
FIELDS = ("r0", "r1", "b", "t", "y")
CAP = (2, 2, 1, 3, 2)
OPS = ("north", "south", "east", "west", "activate", "wait")


@dataclass(frozen=True)
class Layout:
    walls: frozenset
    tiles: tuple  # tiles[i] = cell of tile type i
    start: int

    def tile_at(self, p):
        return self.tiles.index(p) if p in self.tiles else None


@dataclass(frozen=True)
class SWM:
    """A symbolic world model: which operation each action is, and ordered guarded clauses per tile.

    clause = (tile, tests, writes); test = (field, '>=' | '==' | '<=', v); write = (field, '=' | '+' | '^', v).
    The first matching clause fires. No match means nothing happens.
    """
    ops: tuple
    clauses: tuple


def move(layout: Layout, p: int, op: int) -> int:
    r, c = divmod(p, SIZE)
    r, c = r + (op == 1) - (op == 0), c + (op == 2) - (op == 3)
    q = r * SIZE + c
    return q if 0 <= r < SIZE and 0 <= c < SIZE and q not in layout.walls else p


def _holds(tests, f):
    for i, cmp, v in tests:
        x = f[i]
        if not (x >= v if cmp == ">=" else x == v if cmp == "==" else x <= v):
            return False
    return True


def predict(m: SWM, layout: Layout, s: tuple, a: int) -> tuple:
    """Interpret the symbolic model for one step. Guards read pre-step values; the timer ticks last."""
    if s[5]:
        return s
    op, p, f, armed = m.ops[a], s[0], list(s[1:]), False
    if op < 4:
        p = move(layout, p, op)
    elif op == 4 and p in layout.tiles:
        tile, pre = layout.tiles.index(p), s[1:]
        for t, tests, writes in m.clauses:
            if t == tile and _holds(tests, pre):
                for i, kind, v in writes:
                    x = v if kind == "=" else pre[i] + v if kind == "+" else 1 - pre[i]
                    f[i] = min(max(x, 0), CAP[i])
                    armed |= i == 3
                break
    if f[3] > 0 and not armed:
        f[3] -= 1
    return (p, *f)


# --- hidden truth, written independently of the clause language so tests can compare the two -----

@dataclass(frozen=True)
class World:
    family: str
    names: tuple   # public nonsense name of tile type i
    ops: tuple     # action id -> operation
    roles: tuple   # roles[i] = (role, params dict as sorted tuple) of tile type i

    def step(self, layout: Layout, s: tuple, a: int) -> tuple:
        p, r0, r1, b, t, y = s
        if y:
            return s
        r, op, arm = [r0, r1], self.ops[a], None
        if op < 4:
            p = move(layout, p, op)
        elif op == 4 and p in layout.tiles:
            role, q = self.roles[layout.tiles.index(p)]
            q = dict(q)
            if role == "source":
                c = q["ch"]
                r[c] = (0 if q["wrap"] else 2) if r[c] == 2 else r[c] + 1
            elif role == "converter" and r[q["ch"]] >= q["k"]:
                r[q["ch"]] -= q["k"]
                r[1 - q["ch"]] = min(2, r[1 - q["ch"]] + 1)
                b ^= q["flip"]
                arm = q["arm"] or None
            elif role == "switch" and r[q["ch"]] >= q["h"]:
                b ^= 1
                r[q["ch"]] -= q["eat"]
            elif role == "receiver":
                if self.family == "I":
                    ok = r0 >= q["a"] and r1 >= q["b"]
                elif self.family == "L":
                    ok = b == 1 and r[q["ch"]] >= q["a"]
                else:
                    ok = t > 0 and r[q["ch"]] >= 1
                y = 1 if ok else 2 if q["fatal"] else 0
            elif role == "hazard":
                if r[q["ch"]] >= q["h"]:
                    if q["lose"]:
                        y = 2
                    else:
                        r = [0, 0]
                else:
                    b ^= 1
        t = arm if arm else max(0, t - 1)
        return (p, r[0], r[1], b, t, y)

    def oracle(self) -> SWM:
        """The true rules in the clause language."""
        out = []
        for i, (role, q) in enumerate(self.roles):
            q = dict(q)
            c = q.get("ch")
            if role == "source":
                if q["wrap"]:
                    out.append((i, ((c, ">=", 2),), ((c, "=", 0),)))
                out.append((i, (), ((c, "+", 1),)))
            elif role == "converter":
                w = [(c, "+", -q["k"]), (1 - c, "+", 1)] + [(2, "^", 1)] * q["flip"]
                out.append((i, ((c, ">=", q["k"]),), tuple(w + ([(3, "=", q["arm"])] if q["arm"] else []))))
            elif role == "switch":
                out.append((i, ((c, ">=", q["h"]),) if q["h"] else (), ((2, "^", 1),) + (((c, "+", -1),) if q["eat"] else ())))
            elif role == "receiver":
                g = {"I": lambda: ((0, ">=", q["a"]), (1, ">=", q["b"])), "L": lambda: ((2, "==", 1), (c, ">=", q["a"])),
                     "T": lambda: ((3, ">=", 1), (c, ">=", 1))}[self.family]()
                out.append((i, g, ((4, "=", 1),)))
                if q["fatal"]:
                    out.append((i, (), ((4, "=", 2),)))
            else:
                out.append((i, ((c, ">=", q["h"]),), ((4, "=", 2),) if q["lose"] else ((0, "=", 0), (1, "=", 0))))
                out.append((i, (), ((2, "^", 1),)))
        return SWM(self.ops, tuple(out))

    def canonical(self) -> str:
        """Rule graph up to tile names, action ids and swapping the two counters."""
        def key(sw):
            rows = []
            for role, q in self.roles:
                q = dict(q)
                if sw:
                    if "ch" in q:
                        q["ch"] = 1 - q["ch"]
                    if role == "receiver" and self.family == "I":
                        q["a"], q["b"] = q["b"], q["a"]
                rows.append((role, sorted(q.items())))
            return json.dumps(sorted(rows))
        return self.family + min(key(0), key(1))

    def meaning(self) -> str:
        """What the six tiles DO in every context, up to tile order and swapping the counters.

        canonical() keeps parameters that have no effect (a switch with h=0 ignores its channel), so two worlds with
        one meaning can hash into different splits. split() stays as it was, to preserve existing keys; use meaning()
        to exclude such siblings and to cluster statistics.
        """
        lay, act = Layout(frozenset(), (0, 1, 2, 3, 4, 5), 6), self.ops.index(4)

        def table(i, sw):
            out = []
            for r0 in range(3):
                for r1 in range(3):
                    for b in range(2):
                        for t in range(3):
                            x = (r1, r0) if sw else (r0, r1)
                            u = self.step(lay, (i, *x, b, t, 0), act)
                            out.append(((u[2], u[1]) if sw else (u[1], u[2])) + u[3:])
            return out
        keys = [json.dumps(sorted(table(i, sw) for i in range(6))) for sw in (0, 1)]
        return hashlib.sha256(min(keys).encode()).hexdigest()[:16]

    def split(self) -> str:
        if self.family == "T":
            return "held_family"
        h = int.from_bytes(hashlib.sha256(b"L1v1" + self.canonical().encode()).digest()[:4], "big") % 10
        return "train" if h < 7 else "dev" if h == 7 else "held_combo"


def sample_world(rng: random.Random, family: str, split: str | None = None) -> World:
    while True:
        rc = rng.choice
        first = rc((0, 1))
        h = rc((0, 1))
        rec = {"I": dict(a=rc((1, 2)), b=rc((1, 2))), "L": dict(ch=rc((0, 1)), a=rc((1, 2))), "T": dict(ch=rc((0, 1)))}[family]
        roles = [("source", dict(ch=first, wrap=rc((0, 1)))), ("source", dict(ch=1 - first, wrap=rc((0, 1)))),
                 ("converter", dict(ch=rc((0, 1)), k=rc((1, 2)), flip=rc((0, 1)) if family == "L" else 0,
                                    arm=rc((2, 3)) if family == "T" else 0)),
                 ("switch", dict(ch=rc((0, 1)), h=h, eat=rc((0, 1)) if h else 0)),
                 ("receiver", dict(fatal=rc((0, 1)), **rec)),
                 ("hazard", dict(ch=rc((0, 1)), h=rc((1, 2)), lose=rc((0, 1))))]
        rng.shuffle(roles)
        names = set()
        while len(names) < 6:
            names.add(rc("bdfgklmnprstvz") + rc("aeiou") + rc("bdfgklmnprstvz"))
        names = sorted(names)
        rng.shuffle(names)
        ops = list(range(6))
        rng.shuffle(ops)
        w = World(family, tuple(names), tuple(ops), tuple((r, tuple(sorted(q.items()))) for r, q in roles))
        if split is None or w.split() == split:
            return w


def bfs_plan(step, start_state: tuple, max_depth: int, cap: int = 10 ** 9):
    """Shortest action list to y == 1 under `step(s, a)`, or None."""
    if start_state[5]:
        return None
    parent, q = {start_state: None}, deque([(start_state, 0)])
    n = 0
    while q:
        s, d = q.popleft()
        if d == max_depth:
            continue
        for a in range(6):
            n += 1
            if n > cap:
                return None
            u = step(s, a)
            if u in parent:
                continue
            parent[u] = (s, a)
            if u[5] == 1:
                plan = []
                while parent[u]:
                    u, a = parent[u]
                    plan.append(a)
                return plan[::-1]
            if u[5] == 0:
                q.append((u, d + 1))
    return None


def distances(layout: Layout, src: int) -> dict:
    d, q = {src: 0}, deque([src])
    while q:
        p = q.popleft()
        for op in range(4):
            u = move(layout, p, op)
            if u not in d:
                d[u] = d[p] + 1
                q.append(u)
    return d


def tile_plan(m: SWM, layout: Layout, s: tuple, max_len: int):
    """Shortest winning action list under model m, or None. Same length as a primitive-step search, much faster:
    between activations only position and the timer change, so it searches over (tile, counters, bit, timer)."""
    if s[5]:
        return None
    act, dist, best, heap = m.ops.index(4), {}, {s: 0}, [(0, s, ())]
    while heap:
        c, x, seq = heapq.heappop(heap)
        if x[5] == 1:
            plan, p = [], s[0]
            for cell in seq:
                while p != cell:
                    a = next(a for a in range(6) if m.ops[a] < 4 and dist[cell].get(move(layout, p, m.ops[a]), 99) == dist[cell][p] - 1)
                    plan.append(a)
                    p = move(layout, p, m.ops[a])
                plan.append(act)
            return plan
        if x[5] or c > best.get(x, 99):
            continue
        for cell in layout.tiles:
            if cell not in dist:
                dist[cell] = distances(layout, cell)  # walls are symmetric, so distances are too
            d = dist[cell].get(x[0])
            if d is None or c + d + 1 > max_len:
                continue
            u = predict(m, layout, (cell, *x[1:4], max(0, x[4] - d), 0), act)
            if c + d + 1 < best.get(u, 99):
                best[u] = c + d + 1
                heapq.heappush(heap, (c + d + 1, u, seq + (cell,)))
    return None


def initial(layout: Layout) -> tuple:
    return (layout.start, 0, 0, 0, 0, 0)


def sample_layout(rng: random.Random, w: World, near: bool = False, lo: int = 6, hi: int = 14) -> Layout:
    """A layout whose true shortest solution takes lo..hi steps. near=True keeps tiles within 4 of the start."""
    for _ in range(256):
        cells = rng.sample(range(CELLS), 11)
        walls, start = frozenset(cells[:4]), cells[4]
        free = [c for c in range(CELLS) if c not in walls]
        seen, stack = {start}, [start]
        while stack:
            p = stack.pop()
            for op in range(4):
                u = move(Layout(walls, (), 0), p, op)
                if u not in seen:
                    seen.add(u)
                    stack.append(u)
        if len(seen) != len(free):
            continue
        tiles = tuple(cells[5:])
        if near:
            r, c = divmod(start, SIZE)
            pool = [p for p in free if p != start and abs(p // SIZE - r) + abs(p % SIZE - c) <= 4]
            tiles = tuple(rng.sample(pool, 6))
        lay = Layout(walls, tiles, start)
        plan = bfs_plan(lambda s, a: w.step(lay, s, a), initial(lay), hi)
        if plan and len(plan) >= lo:
            return lay
    raise RuntimeError("no admissible layout")


def sample_task(rng: random.Random, family: str, split: str | None, n_test: int = 2):
    """(world, discovery layout, test layouts, rejected). Some graphs, mostly T, can never be won: skip and count them."""
    rejected = 0
    while True:
        w = sample_world(rng, family, split)
        try:
            return w, sample_layout(rng, w, near=True), [sample_layout(rng, w) for _ in range(n_test)], rejected
        except RuntimeError:
            rejected += 1


def observe(w: World, lay: Layout, s: tuple, left: int) -> str:
    return json.dumps({"n": SIZE, "walls": sorted(lay.walls), "tiles": sorted([w.names[i], c] for i, c in enumerate(lay.tiles)),
                       "p": s[0], "r": [s[1], s[2]], "b": s[3], "t": s[4], "y": s[5], "left": left}, separators=(",", ":"))
