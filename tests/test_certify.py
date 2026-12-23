import itertools
import random

from lax.certify import best, mass, sample, space, stops
from lax.explore import explore
from lax.gridworld import SWM, initial, predict
from lax.library import tile_programs
from lax.rewards import task


def setup(key, budget=60):
    w, disc, lays, rng = task(key)
    mem, _, _ = explore(lambda s, a: w.step(disc, s, a), disc, "seek_on", rng, budget=budget)
    return w, lays[4], mem, space(mem)


def run(m, lay, plan):
    s = initial(lay)
    for a in plan:
        s = predict(m, lay, s, a)
    return s[5]


def test_mass_equals_brute_force_over_every_combination():
    checked = 0
    for key in ("train/I/1", "train/L/2", "train/I/3", "train/L/4", "train/L/6"):
        w, lay, mem, sp = setup(key)
        if not sp:
            continue
        ops, H = sp
        H = [h[:3] for h in H]  # at most 3^6 whole models
        rng = random.Random(0)
        plan = best(ops, H, lay, initial(lay), rng)[2] or tuple(rng.randrange(6) for _ in range(12))
        for p in (plan, plan[:-1], tuple(rng.randrange(6) for _ in range(14))):
            win = lose = total = 0
            for c in itertools.product(*H):
                n = 1
                for _, k in c:
                    n *= k
                y = run(SWM(ops, tuple((i, t, u) for i, (q, _) in enumerate(c) for t, u in q)), lay, p)
                win, lose, total = win + n * (y == 1), lose + n * (y == 2), total + n
            a, b = mass(H, initial(lay)[1:], stops(SWM(ops, ()), lay, initial(lay), p))
            assert abs(a - win / total) < 1e-9 and abs(b - lose / total) < 1e-9
            checked += 1
    assert checked >= 9


def test_true_programs_survive_the_evidence_and_a_full_proof_is_true():
    for key in ("train/I/11", "train/L/12", "train/I/13", "train/L/14"):
        w, lay, mem, sp = setup(key, 128)
        if not sp:
            continue
        ops, H = sp
        assert ops == w.ops and all(p in {q for q, _ in h} for p, h in zip(tile_programs(w.oracle()), H))
        win, _, plan = best(ops, H, lay, initial(lay), random.Random(1))
        if win > 1 - 1e-9:
            assert run(w.oracle(), lay, plan) == 1
            assert all(run(sample(ops, H, random.Random(i)), lay, plan) == 1 for i in range(50))
