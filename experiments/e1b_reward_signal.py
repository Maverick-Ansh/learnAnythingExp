"""E1b (CPU): is there anything for a downstream reward to teach?

For each development world, draw up to 8 distinct programs that ALL replay the exploration log perfectly, then
pick one by (a) simplicity, (b) hidden-transition fidelity, (c) wins on 2 reward layouts, (d) the plan's joint
reward 0.65 U + 0.35 P. Score the pick on 2 OTHER layouts. Fidelity and wins here use the true world, so
these are ceilings for what an RL reward could teach, not results of a trained agent.
Astra's gate: the best pick must beat the default by >= 0.10, or candidate generation has to improve first.
"""
import argparse
import json
import multiprocessing as mp
import os
import random

os.environ.setdefault("LAE_MARKS", "8,16,32")
from experiments.e1_cpu_pilot import ci, control, fidelity  # noqa: E402
from lax.explore import explore, fit  # noqa: E402
from lax.gridworld import predict, sample_task  # noqa: E402


def candidates(seed, fam, budget):
    """(world, memory, 4 layouts, up to 8 distinct programs that replay the log perfectly; index 0 = simplest)."""
    rng = random.Random(f"e1b-{seed}-{fam}")
    w, disc, lays, _ = sample_task(rng, fam, "dev", n_test=4)
    mem, _, _ = explore(lambda s, a: w.step(disc, s, a), disc, "disagree", rng, budget=budget)
    C = [fit(mem, rng, sample=False)]
    for _ in range(200):
        m = fit(mem, rng, sample=True)
        if m not in C and all(predict(m, disc, s, a) == u for s, a, u in mem.log):
            C.append(m)
        if len(C) == 8:
            break
    return w, mem, lays, C


def one(job):
    seed, fam, budget = job
    w, mem, lays, C = candidates(seed, fam, budget)
    U = [[control(w, t, [m], random.Random(seed)) for t in lays] for m in C]
    P = [sum(fidelity(w, lays[:2], m, random.Random(seed))) / 2 for m in C]
    rew, test = [sum(u[:2]) / 2 for u in U], [sum(u[2:]) / 2 for u in U]
    J = [.65 * r + .35 * p for r, p in zip(rew, P)]

    def pick(score):  # expected test score over ties, so ties cannot be broken with hidden knowledge
        top = [i for i, v in enumerate(score) if v == max(score)]
        return sum(test[i] for i in top) / len(top)
    return {"graph": w.canonical(), "n": len(C), "default": test[0], "average": sum(test) / len(test), "fidelity": pick(P),
            "task": pick(rew), "joint": pick(J), "ceiling": max(test), "reward_varies": len(set(rew)) > 1}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--worlds", type=int, default=40)
    ap.add_argument("--budget", type=int, default=128)
    a = ap.parse_args()
    with mp.Pool(4) as pool:
        rows = pool.map(one, [(i, f, a.budget) for f in "IL" for i in range(a.worlds)], chunksize=1)
    os.makedirs("results/e1b", exist_ok=True)
    json.dump(rows, open(f"results/e1b/b{a.budget}.json", "w"))
    print(f"budget {a.budget}: {len(rows)} worlds, {len({r['graph'] for r in rows})} graphs, mean candidates {sum(r['n'] for r in rows) / len(rows):.1f}, "
          f"reward differs between candidates in {sum(r['reward_varies'] for r in rows) / len(rows):.0%}")
    for k in ("default", "average", "fidelity", "task", "joint", "ceiling"):
        print(f"  pick by {k:9s} win {ci(rows, lambda r: r[k])}")
    for p, q in (("task", "default"), ("task", "fidelity"), ("joint", "fidelity"), ("ceiling", "default")):
        print(f"  {p} - {q}: {ci(rows, lambda r: r[p] - r[q])}")
