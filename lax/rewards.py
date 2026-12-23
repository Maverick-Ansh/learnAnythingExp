"""Rebuild a world from its key and score rule text against the true world. CPU only, run in worker processes."""
from __future__ import annotations

import os
import random
import re
from functools import lru_cache

os.environ.setdefault("LAE_MARKS", "8,16,32")

from experiments.e1_cpu_pilot import control, fidelity  # noqa: E402
from experiments.e2_architect import errors, evidence, read  # noqa: E402
from lax import rules  # noqa: E402
from lax.explore import explore, fit  # noqa: E402
from lax.gridworld import SWM, predict, sample_task  # noqa: E402

BUDGET = 128
EXPLORER = os.environ.get("LAE_EXPLORER", "disagree")  # E3 used "disagree"; see E1c


def task(key: str):
    split, fam, _ = key.split("/")
    rng = random.Random(f"e3-{key}")
    w, disc, lays, _ = sample_task(rng, fam, split, n_test=6)
    return w, disc, lays, rng


@lru_cache(maxsize=4096)
def world(key: str):
    """key = 'split/family/seed'. Layouts 0-3 are for reward, 4-5 are only ever used for evaluation."""
    w, disc, lays, rng = task(key)
    mem, _, _ = explore(lambda s, a: w.step(disc, s, a), disc, EXPLORER, rng, budget=BUDGET)
    return w, mem, lays


def example(key: str) -> dict:
    w, mem, _ = world(key)
    return {"key": key, "names": list(w.names), "evidence": evidence(mem, w), "graph": w.meaning(),
            "target": rules.render(w.oracle(), w.names).split("\n", 1)[1]}


def shuffled(x, rng):
    """The same world with its objects listed in another order and their names swapped around."""
    old = x["names"]
    order, new = rng.sample(range(6), 6), rng.sample(old, 6)
    ev = [b.split("\n", 1) for b in re.split(r"\n(?=\w+:)", x["evidence"])]
    rule = {n: [r.split(":", 1)[1] for r in x["target"].split("\n") if r.startswith(n + ":")] for n in old}
    return {"names": new, "evidence": "\n".join(f"{new[j]}:\n{ev[i][1]}" for j, i in enumerate(order)),
            "target": "\n".join(f"{new[j]}:{r}" for j, i in enumerate(order) for r in rule[old[i]])}


def accuracy(w, lay, m) -> dict:
    """Exact next-state accuracy over ALL 108 activation contexts (6 tiles x counters x bit, timer 0), by kind of
    true outcome. No sampling, so every candidate for a world answers the same questions."""
    hit, act = {"end": [], "change": [], "same": []}, w.ops.index(4)
    for cell in lay.tiles:
        for r0 in range(3):
            for r1 in range(3):
                for b in range(2):
                    s = (cell, r0, r1, b, 0, 0)
                    u = w.step(lay, s, act)
                    hit["end" if u[5] else "same" if u == s else "change"].append(predict(m, lay, s, act) == u)
    return {k: v for k, v in hit.items() if v}


def balanced(hit: dict) -> dict:
    """fid: mean of changed / unchanged accuracy. fid3: mean over endings, other changes and no-ops."""
    mean = lambda v: sum(v) / len(v)  # noqa: E731
    changed = hit.get("end", []) + hit.get("change", [])
    return {"fid": (mean(changed) + mean(hit["same"])) / 2 if "same" in hit else mean(changed),
            "fid3": mean([mean(v) for v in hit.values()])}


def reward(job) -> dict:
    """job = (key, text). Reward layouts only. An unreadable model scores nothing."""
    key, text = job
    w, mem, lays = world(key)
    try:
        body, m = read(text, w)
    except rules.Reject as e:
        return {"ok": False, "win": 0.0, "fid": 0.0, "fid3": 0.0, "errors": 99, "reject": str(e)}
    return {"ok": True, "win": sum(control(w, t, [m], random.Random(f"{key}/{i}")) for i, t in enumerate(lays[:4])) / 4,
            **balanced(accuracy(w, lays[0], m)), "errors": len(errors(m, mem))}


def evaluate(job) -> dict:
    """job = (key, texts); texts[0] is the greedy answer. Drafts are ranked by replay errors on the log only."""
    key, texts = job
    w, mem, lays = world(key)
    M, first = [], None
    for i, t in enumerate(texts):
        try:
            M.append(read(t, w)[1])
            first = M[0] if i == 0 else first
        except rules.Reject:
            continue
    ranked = sorted(M, key=lambda m: (len(errors(m, mem)), len(m.clauses)))
    empty = SWM(w.ops, ())
    fr = random.Random(key)
    fitted, samples = fit(mem, fr, sample=False), {fit(mem, fr, sample=True) for _ in range(12)}
    greedy = first or empty  # an unreadable greedy answer scores as an empty model
    arms = {"greedy": [greedy], "best+robust": ranked or [empty], "fitter": [fitted], "fitter+robust": [fitted, *samples], "oracle": [w.oracle()]}
    out = {"key": key, "graph": w.meaning(), "usable": len(M) / max(1, len(texts)), "win": {}, "fid": {}}
    for n, ms in arms.items():
        out["win"][n] = sum(control(w, t, ms, random.Random(key)) for t in lays[4:]) / 2
        out["fid"][n] = fidelity(w, lays[4:], ms[0], random.Random(key))
    return out


def manifest(split: str, n: int, seen: set) -> list:
    """First n keys per family whose meaning is new: not in `seen` and not a repeat within the manifest."""
    keys, seen = [], set(seen)
    for f in ("T" if split == "held_family" else "IL"):
        i = got = 0
        while got < n:
            g = task(f"{split}/{f}/{i}")[0].meaning()
            if g not in seen:
                seen.add(g)
                keys.append(f"{split}/{f}/{i}")
                got += 1
            i += 1
    return keys


def meaning(key: str) -> str:
    return task(key)[0].meaning()
