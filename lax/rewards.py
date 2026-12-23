"""Rebuild a world from its key and score rule text against the true world. CPU only, run in worker processes."""
from __future__ import annotations

import os
import random
from functools import lru_cache

os.environ.setdefault("LAE_MARKS", "8,16,32")

from experiments.e1_cpu_pilot import control, fidelity  # noqa: E402
from experiments.e2_architect import errors, evidence, read  # noqa: E402
from lax import rules  # noqa: E402
from lax.explore import explore, fit  # noqa: E402
from lax.gridworld import SWM, sample_task  # noqa: E402

BUDGET = 128


@lru_cache(maxsize=4096)
def world(key: str):
    """key = 'split/family/seed'. Layouts 0-3 are for reward, 4-5 are only ever used for evaluation."""
    split, fam, seed = key.split("/")
    rng = random.Random(f"e3-{key}")
    w, disc, lays, _ = sample_task(rng, fam, split, n_test=6)
    mem, _, _ = explore(lambda s, a: w.step(disc, s, a), disc, "disagree", rng, budget=BUDGET)
    return w, mem, lays


def example(key: str) -> dict:
    w, mem, _ = world(key)
    return {"key": key, "names": list(w.names), "evidence": evidence(mem, w), "graph": w.canonical(),
            "target": rules.render(w.oracle(), w.names).split("\n", 1)[1]}


def reward(job) -> dict:
    """job = (key, text). Reward layouts only. An unreadable model scores nothing."""
    key, text = job
    w, mem, lays = world(key)
    try:
        body, m = read(text, w)
    except rules.Reject as e:
        return {"ok": False, "win": 0.0, "fid": 0.0, "errors": 99, "reject": str(e)}
    r = random.Random(key)
    return {"ok": True, "win": sum(control(w, t, [m], r) for t in lays[:4]) / 4,
            "fid": sum(fidelity(w, lays[:4], m, r, n=32)) / 2, "errors": len(errors(m, mem))}


def evaluate(job) -> dict:
    """job = (key, texts); texts[0] is the greedy answer. Drafts are ranked by replay errors on the log only."""
    key, texts = job
    w, mem, lays = world(key)
    M = []
    for t in texts:
        try:
            M.append(read(t, w)[1])
        except rules.Reject:
            continue
    ranked = sorted(M, key=lambda m: (len(errors(m, mem)), len(m.clauses)))
    empty, r = SWM(w.ops, ()), random.Random(key)
    fr = random.Random(key)
    fitted, samples = fit(mem, fr, sample=False), {fit(mem, fr, sample=True) for _ in range(12)}
    greedy = M[0] if M else empty
    arms = {"greedy": [greedy], "best+robust": ranked or [empty], "fitter": [fitted], "fitter+robust": [fitted, *samples], "oracle": [w.oracle()]}
    out = {"key": key, "graph": w.canonical(), "usable": len(M) / max(1, len(texts)), "win": {}, "fid": {}}
    for n, ms in arms.items():
        out["win"][n] = sum(control(w, t, ms, random.Random(key)) for t in lays[4:]) / 2
        out["fid"][n] = fidelity(w, lays[4:], ms[0], random.Random(key))
    return out
