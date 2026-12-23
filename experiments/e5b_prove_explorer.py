"""E5b (CPU): let the failed proof choose the next experiment.

Same 128 steps, same library, same certificate. Explorers differ only in the plan followed on half of the decisions:
  seek_on   wins under one model sampled by the fitter (adopted in E1c)
  seek_lib  wins under one model sampled from the rule library      -> isolates using training knowledge
  prove     the plan closest to a proof, but not proved yet          -> isolates proof guidance
Primary: share of new-layout tasks whose plan is proved in EVERY surviving model (`provable`), prove - seek_lib.
Registered before any run: pass >= +0.08 with 95% lower bound > 0 on fresh worlds; kill if the upper bound < +0.04.
AMENDED after the pilot, before any fresh world: at 128 steps both library explorers are near the ceiling (0.94, 0.97),
so the confirmation runs at LAE_STEPS=64, chosen from pilot budgets 24, 32, 48, 64, 128. Bars unchanged.
`pilot` = 48 old development worlds. `confirm I|L` = 80 fresh worlds per family, two commands so each stays short.
"""
import json
import multiprocessing as mp
import os
import random
import sys
import time

from experiments.e1_cpu_pilot import ci, control
from lax.certify import best, space
from lax.explore import explore
from lax.gridworld import SWM, initial
from lax.library import committee
from lax.rewards import meaning, task

ARMS = ("seek_on", "seek_lib", "prove")
BUDGET = int(os.environ.get("LAE_STEPS", 128))


def one(key):
    out = {"key": key}
    for st in ARMS:
        w, disc, lays, rng = task(key)
        out["graph"], t = w.meaning(), time.time()
        mem, _, _ = explore(lambda s, a: w.step(disc, s, a), disc, st, rng, budget=BUDGET)
        sec, sp, proved, true = time.time() - t, space(mem), 0, 0
        for j, lay in enumerate(lays[4:]):
            win, _, p = best(*sp, lay, initial(lay), random.Random(f"{key}/{j}"), draws=30) if sp else (0, 0, None)
            if win > 1 - 1e-9:
                s = initial(lay)
                for a in p:
                    s = w.step(lay, s, a)
                proved, true = proved + 1, true + (s[5] == 1)
        lib = committee(mem, random.Random(key), joint=False) or [SWM(w.ops, ())]
        out[st] = {"provable": proved / 2, "proved and false": (proved - true) / 2, "saw success": float(any(u[5] == 1 for _, _, u in mem.log)),
                   "library+robust win": sum(control(w, t, lib, random.Random(key)) for t in lays[4:]) / 2, "sec": sec}
    return out


def fresh(pool, fam, n):
    """Development-split worlds from seed 3000 up, new in meaning to training and to every manifest. Held: excluded only."""
    from lax.library import training_worlds
    used = [f"train/{fam}/{i}" for i in range(1200)] + [k for m in ("dev", "dev2", "held_combo", "held_family") for k in json.load(open(f"results/e3/manifest_{m}.json"))]
    used += [r["key"] for r in json.load(open("results/e1c/confirm.json"))]
    old, keys, c = set(pool.map(meaning, used, chunksize=50)) | {w.meaning() for w in training_worlds()}, [], [f"dev/{fam}/{i}" for i in range(3000, 3000 + 6 * n)]
    for k, g in zip(c, pool.map(meaning, c, chunksize=20)):
        if g not in old and len(keys) < n:
            old.add(g)
            keys.append(k)
    return keys


def report(rows, title):
    print(f"{title}: {len(rows)} worlds, {len({r['graph'] for r in rows})} graphs")
    for m in ("provable", "proved and false", "saw success", "library+robust win", "sec"):
        print(f"  {m:20s}" + "  ".join(f"{st} {sum(r[st][m] for r in rows) / len(rows):.3f}" for st in ARMS)
              + "   prove-seek_lib " + str(ci(rows, lambda r: r["prove"][m] - r["seek_lib"][m])) + "  prove-seek_on " + str(ci(rows, lambda r: r["prove"][m] - r["seek_on"][m])))


if __name__ == "__main__":
    os.makedirs("results/e5", exist_ok=True)
    if sys.argv[1] == "report":
        report([r for f in "IL" for r in json.load(open(f"results/e5/confirm_{f}.json"))], "confirm")
        raise SystemExit
    with mp.Pool(3) as pool:
        keys = json.load(open("results/e3/manifest_dev.json")) if sys.argv[1] == "pilot" else fresh(pool, sys.argv[2], 80)
        rows = pool.map(one, keys, chunksize=2)
    name = ("pilot" if sys.argv[1] == "pilot" else f"confirm_{sys.argv[2]}") + ("" if BUDGET == 128 else f"_{BUDGET}")
    json.dump(rows, open(f"results/e5/{name}.json", "w"))
    report(rows, name)
