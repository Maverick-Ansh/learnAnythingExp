"""Worlds with one object whose behaviour needs a concept the base vocabulary lacks.

A log is a list of events: at each step the player activates an object or waits. Five ordinary objects move the
visible values r0, r1, b. The sixth, the puzzle object, either WORKS or does nothing, depending on a hidden condition
over the past. Conditions are written in a small expression language over history:

    count(x)  times x was activated before now      since(x)  steps since x was last activated (99 = never)
    last      the object activated most recently    step, r0, r1, b    visible values
    integers, + - * %, comparisons, and / or / not. `self` is the puzzle object.

Model output is parsed to an AST and interpreted over this whitelist. Nothing is executed.
"""
from __future__ import annotations

import ast
import keyword
import operator
import random
from dataclasses import dataclass

NEVER = 99
CMP = {ast.GtE: operator.ge, ast.LtE: operator.le, ast.Gt: operator.gt, ast.Lt: operator.lt, ast.Eq: operator.eq, ast.NotEq: operator.ne}
BIN = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul}

# (tier, template). X, Y are two ordinary objects. "menu" and "enum" kinds are within reach of the search baselines;
# "deep" kinds combine more parts than the enumerator tries.
KINDS = {
    "alternates": ("menu", "count(self) % 2 == {c2}"), "charged": ("menu", "count(X) >= {k}"),
    "combo": ("menu", "last == X"), "cooldown": ("menu", "since(self) >= {d}"),
    "clock": ("menu", "step % 3 == {c3}"), "wears_out": ("menu", "count(self) < {k3}"),
    "unlocked": ("enum", "count(X) >= 1 and count(Y) >= {k}"), "sum": ("enum", "r0 + r1 >= {s}"),
    "equal": ("enum", "r0 == r1"), "balance": ("enum", "count(X) > count(Y)"), "window": ("enum", "since(X) <= {d}"),
    "double_ammo": ("deep", "2 * count(X) > count(self)"), "drift": ("deep", "(r0 + count(X)) % 3 == {c3}"),
    "fresher": ("deep", "since(X) < since(Y) and r0 >= 1"), "budget": ("deep", "count(X) + count(Y) > count(self) + 1"),
}


class Reject(ValueError):
    pass


def parse(text: str, names) -> ast.AST:
    """Validate one condition. Raises Reject."""
    if len(text) > 200:
        raise Reject("too long")
    try:
        tree = ast.parse(text.strip(), mode="eval").body
    except (SyntaxError, ValueError, RecursionError, MemoryError) as e:
        raise Reject(f"syntax: {e}")
    ok, n = set(names) | {"self"}, 0
    stack = [tree]
    while stack:
        x = stack.pop()
        n += 1
        if n > 40:
            raise Reject("too complex")
        if isinstance(x, ast.BoolOp):
            stack += x.values
        elif isinstance(x, ast.UnaryOp) and isinstance(x.op, (ast.Not, ast.USub)):
            stack.append(x.operand)
        elif isinstance(x, ast.BinOp) and (type(x.op) in BIN or isinstance(x.op, ast.Mod) and isinstance(x.right, ast.Constant)
                                           and type(x.right.value) is int and 2 <= x.right.value <= 9):
            stack += [x.left, x.right]
        elif isinstance(x, ast.Compare) and all(type(o) in CMP for o in x.ops):
            stack += [x.left, *x.comparators]
        elif isinstance(x, ast.Call) and isinstance(x.func, ast.Name) and x.func.id in ("count", "since") and len(x.args) == 1 \
                and not x.keywords and isinstance(x.args[0], ast.Name) and x.args[0].id in ok:
            continue
        elif isinstance(x, ast.Name) and x.id in ok | {"last", "step", "r0", "r1", "b"}:
            continue
        elif isinstance(x, ast.Constant) and type(x.value) in (int, bool) and abs(x.value) <= 99:
            continue
        else:
            raise Reject(f"not allowed: {ast.unparse(x)[:40]}")
    return tree


def value(x, h):
    """h: dict with step, r0, r1, b, last, self (the puzzle object's name), count{}, seen{}."""
    if isinstance(x, ast.Constant):
        return x.value
    if isinstance(x, ast.Name):
        return h[x.id] if x.id in ("step", "r0", "r1", "b", "last", "self") else x.id
    if isinstance(x, ast.Call):
        o = h["self"] if x.args[0].id == "self" else x.args[0].id
        return h["count"].get(o, 0) if x.func.id == "count" else h["step"] - h["seen"][o] if o in h["seen"] else NEVER
    if isinstance(x, ast.BoolOp):
        f = all if isinstance(x.op, ast.And) else any
        return f(bool(value(v, h)) for v in x.values)
    if isinstance(x, ast.UnaryOp):
        v = value(x.operand, h)
        return not v if isinstance(x.op, ast.Not) else -v
    if isinstance(x, ast.BinOp):
        a, b = value(x.left, h), value(x.right, h)
        return a % b if isinstance(x.op, ast.Mod) else BIN[type(x.op)](a, b)
    a = value(x.left, h)
    for o, c in zip(x.ops, x.comparators):
        b = value(c, h)
        if not CMP[type(o)](a, b):
            return False
        a = b
    return True


def truth(tree, h) -> bool:
    try:
        return bool(value(tree, h))
    except TypeError:  # comparing a name with a number
        return False


@dataclass
class World:
    kind: str
    tier: str
    names: tuple    # names[0] is the puzzle object; names[1..3] move r0, r1, b; the other two do nothing visible
    rule: str

    def play(self, rng: random.Random, n: int) -> list:
        """n random steps. Returns [(step, object or None, (r0, r1, b) before, works or None, history snapshot)]."""
        tree, z = parse(self.rule, self.names), self.names[0]
        h = {"step": 0, "r0": 0, "r1": 0, "b": 0, "last": None, "self": z, "count": {}, "seen": {}}
        log = []
        for t in range(1, n + 1):
            h["step"] = t
            o = z if rng.random() < .4 else rng.choice([None, *self.names[1:]])
            snap = {**h, "count": dict(h["count"]), "seen": dict(h["seen"])}
            log.append((t, o, (h["r0"], h["r1"], h["b"]), truth(tree, h) if o == z else None, snap))
            if o is None:
                continue
            i = self.names.index(o)
            if i in (1, 2):
                h[f"r{i - 1}"] = (h[f"r{i - 1}"] + 1) % 3
            elif i == 3:
                h["b"] ^= 1
            h["count"][o] = h["count"].get(o, 0) + 1
            h["seen"][o], h["last"] = t, o
        return log


def rows(log):
    return [(e[4], e[3]) for e in log if e[3] is not None]


def base_explains(data) -> bool:
    """The current vocabulary: up to two threshold tests on r0, r1, b."""
    atoms = [(k, op, v) for k in ("r0", "r1", "b") for op in (operator.ge, operator.le) for v in (0, 1, 2)]
    sat = [sum(1 << i for i, (h, _) in enumerate(data) if op(h[k], v)) for k, op, v in atoms]
    want, full = sum(1 << i for i, (_, y) in enumerate(data) if y), (1 << len(data)) - 1
    return any((x & y) in (want, full ^ want) for x in sat for y in sat)


def sample(rng: random.Random, kind: str, n: int):
    """A world and a log that the base vocabulary cannot explain, with at least 3 examples of each outcome."""
    tier, t = KINDS[kind]
    while True:
        names = set()
        while len(names) < 6:
            word = rng.choice("bdfgklmnprstvz") + rng.choice("aeiou") + rng.choice("bdfgklmnprstvz")
            if not keyword.iskeyword(word):
                names.add(word)
        names = rng.sample(sorted(names), 6)
        x, y = rng.sample(names[1:], 2)
        rule = t.format(c2=rng.randrange(2), c3=rng.randrange(3), k=rng.choice((2, 3)), k3=rng.choice((3, 4)), d=rng.choice((3, 4, 5)),
                        s=rng.choice((2, 3))).replace("X", x).replace("Y", y)
        w = World(kind, tier, tuple(names), rule)
        log = w.play(rng, n)
        d = rows(log)
        yes = sum(v for _, v in d)
        if min(yes, len(d) - yes) >= 3 and not base_explains(d):
            return w, log


def accuracy(tree, data) -> float:
    """Balanced over the two outcomes."""
    hit = {True: [], False: []}
    for h, y in data:
        hit[y].append(truth(tree, h) == y)
    return sum(sum(v) / len(v) for v in hit.values() if v) / sum(bool(v) for v in hit.values())
