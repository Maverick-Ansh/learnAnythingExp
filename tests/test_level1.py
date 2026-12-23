import random

import pytest

from lax import rules
from lax.gridworld import CELLS, Layout, bfs_plan, initial, predict, sample_task, sample_world, tile_plan


@pytest.mark.parametrize("fam", "ILT")
def test_oracle_clauses_equal_the_independent_truth_everywhere(fam):
    rng = random.Random(0)
    for _ in range(12):
        w = sample_world(rng, fam)
        cells = rng.sample(range(CELLS), 11)
        lay, m = Layout(frozenset(cells[:4]), tuple(cells[5:]), cells[4]), w.oracle()
        for p in (*lay.tiles, lay.start):
            for r0 in range(3):
                for r1 in range(3):
                    for b in range(2):
                        for t in range(4):
                            for y in range(3):
                                for a in range(6):
                                    s = (p, r0, r1, b, t, y)
                                    assert predict(m, lay, s, a) == w.step(lay, s, a), (w.roles, s, a)


@pytest.mark.parametrize("fam", "ILT")
def test_layouts_are_solvable_within_bounds_and_text_roundtrips(fam):
    rng = random.Random(1)
    for i in range(4):
        w, disc, tests, _ = sample_task(rng, fam, None)
        lay = (disc, *tests)[i % 3]
        plan = bfs_plan(lambda s, a: w.step(lay, s, a), initial(lay), 14)
        assert 6 <= len(plan) <= 14
        s = initial(lay)
        for a in plan:
            s = w.step(lay, s, a)
        assert s[5] == 1
        assert rules.parse(rules.render(w.oracle(), w.names), w.names) == w.oracle()


def test_split_is_a_function_of_the_rule_graph_and_t_is_sealed():
    rng, seen = random.Random(2), {}
    for _ in range(1500):
        w = sample_world(rng, rng.choice("ILT"))
        assert seen.setdefault(w.canonical(), w.split()) == w.split()
        assert (w.split() == "held_family") == (w.family == "T")
    assert set(seen.values()) == {"train", "dev", "held_combo", "held_family"}


OK = "actions: 0=north 1=south 2=east 3=west 4=activate 5=wait\n"


@pytest.mark.parametrize("bad", ["", OK + "zuv: r0+=1", OK + "qqq: -> r0+=1", OK + "zuv: if __import__('os') -> y=1",
                                 OK + "zuv: -> y=3", OK + "zuv: -> r0+=1, r0=0", OK + "zuv: -> b+=1",
                                 "actions: 0=north 1=north 2=east 3=west 4=activate 5=wait", OK + "zuv: -> r0+=1\n" * 20])
def test_malformed_models_are_rejected(bad):
    with pytest.raises(rules.Reject):
        rules.parse(bad, ("zuv", "mek", "qaz", "riv", "tof", "bex"))


@pytest.mark.parametrize("fam", "ILT")
def test_tile_planner_matches_primitive_search(fam):
    rng = random.Random(3)
    for _ in range(4):
        w, disc, tests, _ = sample_task(rng, fam, None)
        for lay in (disc, *tests):
            m, s = w.oracle(), initial(lay)
            fast, slow = tile_plan(m, lay, s, 16), bfs_plan(lambda x, a: w.step(lay, x, a), s, 16)
            assert len(fast) == len(slow)
            for a in fast:
                s = w.step(lay, s, a)
            assert s[5] == 1
            assert tile_plan(m, lay, initial(lay), len(slow) - 1) is None


def test_constrained_grammar_covers_every_true_model():
    import re
    rng = random.Random(4)
    for fam in "ILT":
        for _ in range(40):
            w = sample_world(rng, fam)
            body = rules.render(w.oracle(), w.names).split("\n", 1)[1]
            assert re.fullmatch(rules.grammar(w.names), body + "\n```")


def test_meaning_ignores_parameters_without_effect():
    from dataclasses import replace
    rng, n = random.Random(5), 0
    while n < 20:
        w = sample_world(rng, rng.choice("ILT"))
        i = next(i for i, (r, _) in enumerate(w.roles) if r == "switch")
        q = dict(w.roles[i][1])
        flip = lambda **k: replace(w, roles=(*w.roles[:i], ("switch", tuple(sorted({**q, **k}.items()))), *w.roles[i + 1:]))  # noqa: E731
        if q["h"] == 0:
            n += 1
            assert flip(ch=1 - q["ch"]).meaning() == w.meaning()
            assert flip(h=1).meaning() != w.meaning()
        assert replace(w, roles=w.roles[::-1]).meaning() == w.meaning()


def test_reward_probes_do_not_depend_on_the_candidate():
    from lax.rewards import accuracy, balanced, world
    w, _, lays = world("train/I/1")
    empty = type(w.oracle())(w.ops, ())
    a, b = accuracy(w, lays[0], w.oracle()), accuracy(w, lays[0], empty)
    assert {k: len(v) for k, v in a.items()} == {k: len(v) for k, v in b.items()} and sum(map(len, a.values())) == 108
    assert balanced(a) == {"fid": 1.0, "fid3": 1.0} and balanced(b)["fid"] == 0.5


def test_shuffled_example_is_the_same_world():
    """Renaming and reordering the objects must keep every object's evidence with its own rules."""
    import random
    import re
    from lax.rewards import example, shuffled
    for key in ("train/I/7", "train/L/8"):
        x = example(key)
        y = shuffled(x, random.Random(3))

        def pairs(e):
            ev = {b.split(":", 1)[0]: b.split("\n", 1)[1] for b in re.split(r"\n(?=\w+:)", e["evidence"])}
            return sorted((ev[n], tuple(r.split(":", 1)[1] for r in e["target"].split("\n") if r.startswith(n + ":"))) for n in e["names"])
        assert pairs(x) == pairs(y) and sorted(x["names"]) == sorted(y["names"]) and x["evidence"] != y["evidence"]
