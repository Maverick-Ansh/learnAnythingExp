"""E5 (CPU): an agent PROVES a plan in its learned world model. How often is the proof true in the real world?

120 worlds of manifest_dev2, 2 new layouts each, 128 exploration steps. No replanning: the plan runs exactly as proved.
A claim is made only if the plan wins in  one = the single likeliest model;  nine = the nine likeliest library models;
all = every model in the space (exact, see lax/certify.py). Reported: how often a claim is made, how often it is true.
`I-only` gives the agent a library without latch worlds and tests on latch worlds: its assumption is false.
python -m experiments.e5_proof_transfer
"""
import json
import multiprocessing as mp
import os
import random

from experiments.e1_cpu_pilot import ci
from lax.certify import best, mass, space, stops, top
from lax.explore import explore
from lax.gridworld import initial, predict, tile_plan
from lax.library import committee, tile_programs
from lax.rewards import task


def real(w, lay, plan):
    s = initial(lay)
    for a in plan:
        s = w.step(lay, s, a)
    return s[5]


def one(job):
    key, explorer, families = job
    w, disc, lays, rng = task(key)
    mem, _, _ = explore(lambda s, a: w.step(disc, s, a), disc, explorer, rng, budget=128)
    out, sp = {"key": key, "graph": w.meaning(), "explorer": explorer, "families": families, "tasks": []}, space(mem, families)
    out["explained"] = sp is not None
    out["truth_in_space"] = sp is not None and sp[0] == w.ops and all(p in {q for q, _ in h} for p, h in zip(tile_programs(w.oracle()), sp[1]))
    nine = committee(mem, random.Random(key), joint=False) if families == "IL" else []
    for j, lay in enumerate(lays[4:]):
        s, t = initial(lay), {}
        if sp:
            ops, H = sp
            p1 = tile_plan(m1 := top(ops, H), lay, s, 16)
            if p1:
                t["one"] = [real(w, lay, p1), mass(H, s[1:], stops(m1, lay, s, p1))[0]]
            for p in sorted({tuple(p) for m in nine if (p := tile_plan(m, lay, s, 16))}, key=len):
                if all(run(m, lay, s, p) == 1 for m in nine):
                    t["nine"] = [real(w, lay, p), None]
                    break
            win, lose, p = best(ops, H, lay, s, random.Random(f"{key}/{j}"))
            if p:
                t["best"] = [real(w, lay, p), win, lose]
                if win > 1 - 1e-9:
                    t["all"] = [real(w, lay, p), win]
        out["tasks"].append(t)
    return out


def run(m, lay, s, plan):
    for a in plan:
        s = predict(m, lay, s, a)
    return s[5]


if __name__ == "__main__":
    keys = json.load(open("results/e3/manifest_dev2.json"))
    jobs = [(k, e, "IL") for e in ("disagree", "seek_on") for k in keys] + [(k, "seek_on", "I") for k in keys if "/L/" in k]
    with mp.Pool(3) as pool:
        R = pool.map(one, jobs, chunksize=4)
    os.makedirs("results/e5", exist_ok=True)
    json.dump(R, open("results/e5/transfer.json", "w"))
    for e, f, name in (("disagree", "IL", "old explorer"), ("seek_on", "IL", "new explorer"), ("seek_on", "I", "new explorer, I-only library, latch worlds")):
        X = [r for r in R if (r["explorer"], r["families"]) == (e, f)]
        print(f"== {name}: {len(X)} worlds, evidence explained in {sum(r['explained'] for r in X)}, truth inside the space in {sum(r['truth_in_space'] for r in X)}")
        for c in ("one", "nine", "all"):
            T = [(r["graph"], t[c][0]) for r in X for t in r["tasks"] if c in t]
            if T:
                rows = [{"graph": g, "v": float(v == 1)} for g, v in T]
                print(f"   proved in {c:5s} claims {len(T):3d}/{2 * len(X)}  true {sum(v == 1 for _, v in T)}/{len(T)} {ci(rows, lambda r: r['v'])}  fatal {sum(v == 2 for _, v in T)}")
        B = [t["best"] for r in X for t in r["tasks"] if "best" in t]
        for lo, hi in ((0, .25), (.25, .5), (.5, .75), (.75, .95), (.95, 1 - 1e-9), (1 - 1e-9, 2)):
            Q = [b for b in B if lo <= b[1] < hi]
            if Q:
                print(f"      best plan's win mass {lo:.2f}-{min(hi, 1):.2f}: n={len(Q):3d}  mean mass {sum(b[1] for b in Q) / len(Q):.2f}  really wins {sum(b[0] == 1 for b in Q) / len(Q):.2f}")
