"""E1c (CPU): does trying to win while exploring give better logs than disagreement alone?

`pick` compares variants on the 48 clean development worlds. `confirm` tests the picked one on fresh development-split
worlds (seeds from 1000, meanings unseen in training, in the first set and in the held manifests). Budget 128 steps.
Rule fixed before `confirm` ran: adopt `seek_on` if its gain in "fitter+robust win" over "disagree" has a 95% lower
bound above 0 and "library+robust win" does not drop.
python -m experiments.e1c_seek pick | confirm seek_on
"""
import json
import multiprocessing as mp
import random
import sys

from experiments.e1_cpu_pilot import ci
from experiments.e3_diagnose import finish
from lax import rules
from lax.explore import explore, fit
from lax.gridworld import SWM
from lax.library import build, committee, explains, tile_programs, training_worlds
from lax.rewards import control, meaning, task

ARMS = ("disagree", "seek", "seek_on")


def right_kind(w, mem):
    """Library posterior on the true kind of finish, from the finishing tile's rows. 0.5 if nothing explains them."""
    goal = next(i for i, p in enumerate(tile_programs(w.oracle())) if any((4, "=", 1) in x for _, x in p))
    rows, latch, n = mem.rows(goal, w.ops.index(4)), 0, 0
    for p, c in build()[0].items():
        g = [t for t, x in p if (4, "=", 1) in x]
        if g and explains(p, rows):
            n += c
            latch += c * any(x[0] == 2 for t in g for x in t)
    p = latch / n if n else .5
    return p if finish(rules.render(w.oracle(), w.names)) == "latch" else 1 - p


def one(job):
    key, arms = job
    out = {"key": key}
    for st in arms:
        w, disc, lays, rng = task(key)
        out["graph"] = w.meaning()
        mem, _, _ = explore(lambda s, a: w.step(disc, s, a), disc, st, rng, budget=128)
        r = random.Random(key)
        f, lib = [fit(mem, r, sample=False), *{fit(mem, r, sample=True) for _ in range(12)}], committee(mem, r, joint=False)
        win = lambda ms: sum(control(w, t, ms or [SWM(w.ops, ())], random.Random(key)) for t in lays[4:]) / 2  # noqa: E731
        out[st] = {"saw success": float(any(u[5] == 1 for _, _, u in mem.log)), "right kind of finish": right_kind(w, mem),
                   "fitter+robust win": win(f), "library+robust win": win(lib)}
    return out


def fresh(pool, n):
    """n worlds per family from seed 1000 up whose meaning is new. Held worlds are only excluded, never scored."""
    old = {w.meaning() for w in training_worlds()}
    used = [f"train/{f}/{i}" for i in range(1200) for f in "IL"]
    for m in ("dev", "held_combo", "held_family"):
        used += json.load(open(f"results/e3/manifest_{m}.json"))
    old |= set(pool.map(meaning, used, chunksize=50))
    keys = []
    for f in "IL":
        c, got = [f"dev/{f}/{i}" for i in range(1000, 1000 + 4 * n)], 0
        for k, g in zip(c, pool.map(meaning, c, chunksize=20)):
            if g not in old and got < n:
                old.add(g)
                keys.append(k)
                got += 1
    return keys


if __name__ == "__main__":
    stage, arms = sys.argv[1], ARMS if sys.argv[1] == "pick" else ("disagree", sys.argv[2])
    with mp.Pool(4) as pool:
        keys = json.load(open("results/e3/manifest_dev.json")) if stage == "pick" else fresh(pool, 120)
        rows = pool.map(one, [(k, arms) for k in keys], chunksize=2)
    json.dump(rows, open(f"results/e1c/{stage}.json", "w"))
    print(f"{stage}: {len(rows)} worlds, {len({r['graph'] for r in rows})} graphs")
    for m in rows[0]["disagree"]:
        for st in arms:
            d = "" if st == "disagree" else f"   vs disagree {ci(rows, lambda r: r[st][m] - r['disagree'][m])}"
            print(f"  {m:22s} {st:9s} {ci(rows, lambda r: r[st][m])}{d}")
