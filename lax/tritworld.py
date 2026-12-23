"""Level 0 sandbox: a deterministic machine with four trits and four opaque actions.

Each action applies one hidden rule to the pre-step state. Families differ in the non-add rule:
  A (train): x_d += g * x_s      B (train): swap x_d, x_s      C (held out): x_d = x_s + g
Every world has exactly two plain adds (x_d += g) and two family rules. Destinations form a
permutation. Register and action labels are shuffled. Nothing here is ever shown to a model
except transitions, starts and goals.
"""
from __future__ import annotations

import hashlib
import itertools
import random
from dataclasses import dataclass

N, K, M = 4, 4, 3  # registers, actions, modulus
STATES = tuple(itertools.product(range(M), repeat=N))
INDEX = {s: i for i, s in enumerate(STATES)}
TRIPLES = tuple(itertools.product(range(K), repeat=3))
SPECIAL = {"A": "smul", "B": "swap", "C": "set"}

Rule = tuple  # (kind, dest, source, sign)


def apply_rule(rule: Rule, s: tuple) -> tuple:
    kind, d, r, g = rule
    x = list(s)
    if kind == "add":
        x[d] = (s[d] + g) % M
    elif kind == "smul":
        x[d] = (s[d] + g * s[r]) % M
    elif kind == "swap":
        x[d], x[r] = s[r], s[d]
    elif kind == "set":
        x[d] = (s[r] + g) % M
    else:
        raise ValueError(kind)
    return tuple(x)


def rule_text(rule: Rule) -> str:
    kind, d, r, g = rule
    sg = "+" if g > 0 else "-"
    return {
        "add": f"s[{d}] becomes (s[{d}] {sg} 1) % 3",
        "smul": f"s[{d}] becomes (s[{d}] {sg} s[{r}]) % 3",
        "swap": f"s[{d}] and s[{r}] exchange values",
        "set": f"s[{d}] becomes (s[{r}] {sg} 1) % 3",
    }[kind] + "; everything else is unchanged"


@dataclass(frozen=True)
class World:
    family: str
    rules: tuple  # one Rule per action id

    def step(self, s: tuple, a: int) -> tuple:
        return apply_rule(self.rules[a], s)

    def table(self) -> tuple:
        return tuple(tuple(self.step(s, a) for a in range(K)) for s in STATES)

    def canonical(self) -> tuple:
        """Rule graph up to relabelling registers and actions; used for the train/test split."""
        best = None
        for p in itertools.permutations(range(N)):
            rows = []
            for kind, d, r, g in self.rules:
                if kind == "add":
                    rows.append((kind, p[d], -1, g))
                elif kind == "swap":
                    rows.append((kind, *sorted((p[d], p[r])), 0))
                else:
                    rows.append((kind, p[d], p[r], g))
            key = tuple(sorted(rows))
            if best is None or key < best:
                best = key
        return best

    def split(self) -> str:
        """'held_family' for C; otherwise 20% of canonical rule graphs are held-out combinations."""
        if self.family == "C":
            return "held_family"
        h = hashlib.sha256(repr(self.canonical()).encode()).digest()[0]
        return "held_combo" if h < 51 else "train"


def sample_world(rng: random.Random, family: str, split: str | None = None) -> World:
    while True:
        dests = rng.sample(range(N), N)
        special = set(rng.sample(range(K), 2))
        rules = []
        for a in range(K):
            d, g = dests[a], rng.choice((1, -1))
            r = rng.choice([i for i in range(N) if i != d])
            rules.append((SPECIAL[family] if a in special else "add", d, r, g))
        w = World(family, tuple(rules))
        if split is None or w.split() == split:
            return w


def rollout(table: tuple, s: tuple, plan) -> tuple:
    for a in plan:
        s = table[INDEX[s]][a]
    return s


def sample_probes(rng: random.Random, w: World, per_action: int = 4) -> list:
    probes = [(s, a, w.step(s, a)) for a in range(K) for s in rng.sample(STATES, per_action)]
    rng.shuffle(probes)
    return probes


def sample_goal(rng: random.Random, w: World, depth: int = 3):
    """A (start, goal) pair whose shortest solution is exactly `depth` actions."""
    table = w.table()
    for _ in range(1000):
        s = rng.choice(STATES)
        seen, frontier = {s}, {s}
        for _ in range(depth):
            frontier = {t for u in frontier for t in table[INDEX[u]]} - seen
            seen |= frontier
        if frontier:
            return s, rng.choice(sorted(frontier))
    raise RuntimeError("no goal at that depth")


def endpoint_menu(table: tuple, s: tuple) -> list:
    """Distinct predicted endpoints of all 64 plans, sorted by endpoint, one representative each."""
    menu = {}
    for t in TRIPLES:
        menu.setdefault(rollout(table, s, t), t)
    return sorted(menu.items())


# --- enumerative synthesis baseline: brute force over the true rule grammar -------------------

def rule_grammar() -> list:
    rules = [("add", d, -1, g) for d in range(N) for g in (1, -1)]
    for d, r in itertools.permutations(range(N), 2):
        if d < r:
            rules.append(("swap", d, r, 1))
        rules += [(k, d, r, g) for k in ("smul", "set") for g in (1, -1)]
    return rules


GRAMMAR = rule_grammar()


def synthesize(probes: list, rng: random.Random):
    """Per action, all grammar rules that fit the probes. Returns (table, n_consistent_per_action).

    Plain adds are preferred (they are the simplest); remaining ties break at random.
    """
    chosen, counts = [], []
    for a in range(K):
        fits = [r for r in GRAMMAR if all(apply_rule(r, s) == t for s, b, t in probes if b == a)]
        counts.append(len(fits))
        adds = [r for r in fits if r[0] == "add"]
        chosen.append(rng.choice(adds or fits) if fits else ("add", 0, -1, 1))
    return tuple(tuple(apply_rule(chosen[a], s) for a in range(K)) for s in STATES), counts
