import random

import pytest

from lax import swm
from lax.tritworld import (GRAMMAR, INDEX, K, STATES, TRIPLES, apply_rule, endpoint_menu, rollout,
                           sample_goal, sample_probes, sample_world, synthesize)

ID = "(s[0], s[1], s[2], s[3])"


def prog(*rows):
    return "def step(s, a):\n    return (" + ", ".join(rows) + ")[a]"


def expr_rows(w):
    rows = []
    for kind, d, r, g in w.rules:
        x = [f"s[{i}]" for i in range(4)]
        if kind == "add":
            x[d] = f"(s[{d}] + {g}) % 3"
        elif kind == "smul":
            x[d] = f"(s[{d}] + {g} * s[{r}]) % 3"
        elif kind == "swap":
            x[d], x[r] = x[r], x[d]
        else:
            x[d] = f"(s[{r}] + {g}) % 3"
        rows.append("(" + ", ".join(x) + ")")
    return rows


@pytest.mark.parametrize("fam", "ABC")
def test_true_rules_are_expressible_in_the_swm_grammar(fam):
    rng = random.Random(0)
    for _ in range(30):
        w = sample_world(rng, fam)
        assert swm.compile_table(prog(*expr_rows(w))) == w.table()


@pytest.mark.parametrize("fam", "ABC")
def test_world_shape_and_goal_depth(fam):
    rng = random.Random(1)
    for _ in range(30):
        w = sample_world(rng, fam)
        assert sum(r[0] == "add" for r in w.rules) == 2
        s, g = sample_goal(rng, w)
        t = w.table()
        assert any(rollout(t, s, p) == g for p in TRIPLES)
        assert g != s and all(rollout(t, s, p[:k]) != g for p in TRIPLES for k in (1, 2))
        assert g in dict(endpoint_menu(t, s))


def test_splits_are_disjoint_by_canonical_graph():
    rng = random.Random(2)
    seen = {}
    for _ in range(400):
        w = sample_world(rng, rng.choice("AB"))
        assert seen.setdefault(w.canonical(), w.split()) == w.split()
    assert set(seen.values()) == {"train", "held_combo"}


def test_probes_are_true_and_balanced():
    rng = random.Random(3)
    w = sample_world(rng, "A")
    p = sample_probes(rng, w)
    assert len(p) == 16 and all(w.step(s, a) == t for s, a, t in p)
    assert all(len({s for s, b, _ in p if b == a}) == 4 for a in range(K))


def test_synthesizer_always_contains_the_truth():
    rng = random.Random(4)
    for fam in "ABC":
        w = sample_world(rng, fam)
        p = sample_probes(rng, w)
        for a, rule in enumerate(w.rules):
            table = [apply_rule(rule, s) for s in STATES]
            assert any([apply_rule(r, s) for s in STATES] == table for r in GRAMMAR)
        table, counts = synthesize(p, rng)
        assert min(counts) >= 1
        assert not swm.contradictions(table, p)


@pytest.mark.parametrize("bad", [
    "import os\n" + prog(ID, ID, ID, ID),
    prog("(__import__('os'), 0, 0, 0)", ID, ID, ID),
    prog("(s[0], s[1], s[2], s[4])", ID, ID, ID),
    prog("(s[0] + 1, s[1], s[2], s[3])", ID, ID, ID),
    prog("(s[0] ** 9, s[1], s[2], s[3])", ID, ID, ID),
    prog(ID, ID, ID),
    "def step(s, a):\n    while True: pass",
    "def step(s, a)",
    "def step(s, a):\n    return " + "(" * 3000 + "s" + ")" * 3000,
])
def test_untrusted_programs_are_rejected_not_run(bad):
    with pytest.raises(swm.Reject):
        swm.compile_table(bad)


def test_score_ignores_probed_transitions():
    rng = random.Random(5)
    w = sample_world(rng, "B")
    p = sample_probes(rng, w)
    t = w.table()
    assert swm.score(t, t, p) == {"unseen_acc": 1.0, "actions_exact": 4}
    memorized = [list(row) for row in swm.compile_table(prog(ID, ID, ID, ID))]
    for s, a, y in p:
        memorized[INDEX[s]][a] = y
    assert swm.score(memorized, t, p)["unseen_acc"] < 0.5
