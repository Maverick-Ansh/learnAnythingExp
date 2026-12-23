import random

import pytest

from lax.concept_search import enumerate_fits, refit
from lax.concepts import KINDS, Reject, accuracy, parse, rows, sample, truth


@pytest.mark.parametrize("kind", list(KINDS))
def test_true_rule_explains_log_and_survives_wrong_constants(kind):
    rng = random.Random(kind)
    w, log = sample(rng, kind, 80)
    d, t = rows(log), rows(w.play(rng, 200))
    tree = parse(w.rule, w.names)
    assert accuracy(tree, d) == accuracy(tree, t) == 1.0
    assert refit(tree, d)[:2] == (0, 0)


def test_refit_repairs_numbers_but_not_ideas():
    rng = random.Random(0)
    w, log = sample(rng, "charged", 80)
    x = w.rule.split("(")[1].split(")")[0]
    assert refit(parse(f"count({x}) >= 7", w.names), rows(log))[0] == 0
    assert refit(parse("b == 1", w.names), rows(log))[0] > 0


def test_every_enumerated_fit_really_fits():
    for kind in ("combo", "unlocked", "fresher"):
        w, log = sample(random.Random(1), kind, 80)
        d = rows(log)
        for f in enumerate_fits(w.names, d)[0][:50]:
            assert all(truth(parse(f, w.names), h) == y for h, y in d)


@pytest.mark.parametrize("bad", ["__import__('os')", "count(zzz) > 1", "[1 for _ in b]", "step ** 9", "count", "lambda: 1", "step % r0 == 1", "1" * 300])
def test_bad_conditions_are_rejected(bad):
    with pytest.raises(Reject):
        parse(bad, ("zuv", "mek", "qaz", "riv", "tof", "bex"))
