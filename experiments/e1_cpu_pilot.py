"""E1: Level 1 with no LLM at all. Is it learnable, solvable, and does choosing experiments help?

Development split only (families I and L). T and held_combo stay sealed. Every strategy sees the same
worlds and layouts; the fitter and planner are the same. Win = reaching the goal on a NEW layout of the same
world in 16 steps, with the model frozen after exploration.
"""
import argparse
import json
import multiprocessing as mp
import os
import random

from lax.explore import Memory, explore, fit, route
from lax.gridworld import initial, predict, sample_task, tile_plan

STRATS = ("random", "coverage", "disagree", "scrambled")
MARKS = tuple(int(x) for x in os.environ.get("LAE_MARKS", "8,16,32").split(","))
B, H = MARKS[-1], MARKS[-2]


def best_plan(lay, models, s, left):
    """Among the plans each model believes in, the one that wins under most of the models (then the shortest)."""
    plans = {tuple(p) for m in models if (p := tile_plan(m, lay, s, left))}

    def votes(p):
        n = 0
        for m in models:
            x = s
            for a in p:
                x = predict(m, lay, x, a)
            n += x[5] == 1
        return n
    return max(plans, key=lambda p: (votes(p), -len(p), p), default=None)


def control(w, lay, models, rng, steps=16):
    """Follow the best plan, replanning when reality departs from models[0]. If none sees a win, tour the tiles."""
    s, todo, plan, m0 = initial(lay), list(range(6)), None, models[0]
    rng.shuffle(todo)
    for k in range(steps):
        if not plan:
            plan = list(best_plan(lay, models, s, steps - k) or ())
        if plan:
            a = plan.pop(0)
        else:
            here = lay.tile_at(s[0])
            if here in todo:
                todo.remove(here)
                a = m0.ops.index(4)
            else:
                r = min((route(lay, m0.ops, s[0], lay.tiles[i]) or [0] for i in todo), key=len, default=[rng.randrange(6)])
                a = r[0]
        guess, s = predict(m0, lay, s, a), w.step(lay, s, a)
        if s != guess:
            plan = None
        if s[5]:
            break
    return s[5] == 1


def fidelity(w, lays, model, rng, n=64):
    """Exact next-state accuracy on activations, balanced between ones that change something and ones that do not."""
    hit = {True: [], False: []}
    for _ in range(2000):
        lay = rng.choice(lays)
        s = (rng.choice(lay.tiles), rng.randrange(3), rng.randrange(3), rng.randrange(2), 0, 0)
        a = w.ops.index(4)
        u = w.step(lay, s, a)
        k = u != s
        if len(hit[k]) < n:
            hit[k].append(predict(model, lay, s, a) == u)
    return [sum(v) / max(1, len(v)) for v in (hit[True], hit[False])]


def one(job):
    seed, fam, split = job
    rng = random.Random(f"e1-{seed}-{fam}-{split}")
    w, disc, tests, rejected = sample_task(rng, fam, split)
    out = {"id": f"{fam}-{seed}", "graph": w.canonical(), "rejected": rejected, "win": {}, "fid": {}}
    base = rng.randrange(10 ** 9)

    def score(name, model, committee=()):
        out["win"][name] = sum(control(w, t, [model], random.Random(base)) for t in tests) / len(tests)
        if committee:
            out["win"][name + "+robust"] = sum(control(w, t, [model, *committee], random.Random(base)) for t in tests) / len(tests)
        out["fid"][name] = fidelity(w, tests, model, r)
    for st in STRATS:
        mem, cut, fb = explore(lambda s, a: w.step(disc, s, a), disc, st, random.Random(base), budget=B, marks=MARKS)
        for b in MARKS:
            part = Memory(disc)
            part.log = mem.log[:cut.get(b, len(mem.log))]
            r = random.Random(base)
            score(f"{st}@{b}", fit(part, r, sample=False), {fit(part, r, sample=True) for _ in range(12)} if b >= H else ())
        out[f"fallback_{st}"] = fb
        out[f"wins_seen_{st}"] = sum(u[5] == 1 for _, _, u in mem.log)
    score("oracle", w.oracle())
    score("tour", type(w.oracle())(w.ops, ()))
    out["win"]["random_actions"] = 0
    for t in tests:
        r = random.Random(base)
        for _ in range(64):
            s = initial(t)
            for _ in range(16):
                s = w.step(t, s, r.randrange(6))
            out["win"]["random_actions"] += (s[5] == 1) / 64 / len(tests)
    return out


def ci(rows, f, n=4000):
    """Paired bootstrap over distinct rule graphs."""
    g = {}
    for r in rows:
        g.setdefault(r["graph"], []).append(f(r))
    v, rng = [sum(x) / len(x) for x in g.values()], random.Random(0)
    b = sorted(sum(rng.choices(v, k=len(v))) / len(v) for _ in range(n))
    return [round(sum(v) / len(v), 3), round(b[int(.025 * n)], 3), round(b[int(.975 * n)], 3)]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--worlds", type=int, default=24, help="per family")
    ap.add_argument("--split", default="dev")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default="results/e1")
    a = ap.parse_args()
    if a.split not in ("dev", "train"):
        raise SystemExit("held splits stay sealed until a design is frozen")
    with mp.Pool(a.workers) as pool:
        rows = pool.map(one, [(i, f, a.split) for f in "IL" for i in range(a.worlds)], chunksize=1)
    os.makedirs(a.out, exist_ok=True)
    with open(f"{a.out}/rows.jsonl", "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    print(f"{len(rows)} worlds, {len({r['graph'] for r in rows})} distinct graphs, rejected {sum(r['rejected'] for r in rows)}")
    for k in rows[0]["win"]:
        fid = [sum(r["fid"][k][i] for r in rows) / len(rows) for i in (0, 1)] if k in rows[0]["fid"] else ["-", "-"]
        print(f"{k:22s} win {ci(rows, lambda r: r['win'][k])}  fidelity changed/unchanged {fid}")
    for x, y in [(f"disagree@{m}+robust", f"{o}@{m}+robust") for m in (H, B) for o in ("random", "coverage", "scrambled")] + [
            (f"disagree@{B}+robust", f"disagree@{B}"), ("oracle", f"disagree@{B}+robust"), (f"disagree@{B}+robust", "tour")]:
        print(f"{x} - {y}: {ci(rows, lambda r: r['win'][x] - r['win'][y])}")
    print({s: round(sum(r[f"wins_seen_{s}"] > 0 for r in rows) / len(rows), 2) for s in STRATS}, "saw a win while exploring")
