"""Which finishing condition does each trained Architect write, by true world family? python -m experiments.e3_diagnose

Reads saved evaluations only. 'latch' = some rule that ends with success tests b; 'counters' = tests r0/r1 only.
"""
import json
import re
from collections import Counter

from experiments.e2_architect import errors
from lax import rules
from lax.rewards import read, world


def finish(text):
    g = [m.group(1) or "" for m in re.finditer(r"^\w+:(?: if (.*?))? -> .*y=1\b", text, re.M)]
    return "none" if not g else "latch" if any("b==" in x for x in g) else "counters" if any(g) else "always"


if __name__ == "__main__":
    for m in ("sft", "pred0", "joint0", "pred30"):
        try:
            R = json.load(open(f"results/e3/eval_{m}_dev.json"))
        except FileNotFoundError:
            continue
        for fam in "IL":
            X = [r for r in R if r["key"].split("/")[1] == fam]
            drafts, best, clean, uniq = Counter(), [], [], []
            for r in X:
                w, mem, _ = world(r["key"])
                truth = finish(rules.render(w.oracle(), w.names))
                E = []
                for t in r["texts"]:
                    drafts[finish(t)] += 1
                    try:
                        E.append((len(errors(read(t, w)[1], mem)), t))
                    except rules.Reject:
                        pass
                if E:
                    e, t = min(E, key=lambda x: x[0])
                    best.append(finish(t) == truth)
                    clean.append(e == 0)
                uniq.append(len({t for t in r["texts"]}))
            n = sum(drafts.values())
            print(f"{m:7s} {fam} truth={truth:8s} drafts " + " ".join(f"{k}={v / n:.2f}" for k, v in drafts.most_common())
                  + f" | best draft has the right kind {sum(best) / len(X):.2f}, replays whole log {sum(clean) / len(X):.2f}, distinct drafts {sum(uniq) / len(X):.1f}/9")


def identifiable(key):
    """Posterior mass on the right kind of finish for the true finishing tile: library programs that replay its rows."""
    from lax.library import build, explains, tile_programs
    w, mem, _ = world(key)
    goal = next(i for i, p in enumerate(tile_programs(w.oracle())) if any((4, "=", 1) in x for _, x in p))
    rows = mem.rows(goal, w.ops.index(4))
    truth, mass = finish(rules.render(w.oracle(), w.names)), Counter()
    for p, n in build()[0].items():
        g = [t for t, x in p if (4, "=", 1) in x]
        if g and explains(p, rows):
            mass["latch" if any(c[0] == 2 for t in g for c in t) else "counters"] += n
    z = sum(mass.values())
    return key.split("/")[1], any(b[4] == 1 for _, b in rows), mass[truth] / z if z else None


def push(m="sft"):
    """Mean within-world standardised advantage of each finish kind among saved drafts: where a reward would move them."""
    from lax.rewards import reward
    out = {}
    for r in json.load(open(f"results/e3/eval_{m}_dev.json")):
        R = [(finish(t), reward((r["key"], t))) for t in r["texts"]]
        for name, f in (("pred", lambda x: x["fid"]), ("pred3", lambda x: x["fid3"]), ("joint", lambda x: .35 * x["fid"] + .65 * x["win"])):
            v = [f(x) if x["ok"] else -.5 for _, x in R]
            mu = sum(v) / len(v)
            sd = (sum((x - mu) ** 2 for x in v) / len(v)) ** .5
            for (k, _), x in zip(R, v):
                out.setdefault((name, r["key"].split("/")[1], k), []).append((x - mu) / (sd + 1e-4) if sd > 1e-6 else 0.0)
    return out


if __name__ == "__main__":
    I = [identifiable(k) for k in json.load(open("results/e3/manifest_dev.json"))]
    for fam in "IL":
        x = [(s, p) for f, s, p in I if f == fam]
        ps = [p for _, p in x if p is not None]
        print(f"log -> finish kind, {fam}: success seen in {sum(s for s, _ in x)}/{len(x)}; right kind is more likely in "
              f"{sum(p > .5 for p in ps)}/{len(ps)}, certain in {sum(p == 1 for p in ps)}, mean probability {sum(ps) / len(ps):.2f}")
    O = push()
    for name in ("pred", "pred3", "joint"):
        for fam in "IL":
            print(f"push from {name:5s} on {fam}: " + "  ".join(f"{k} {sum(O[name, fam, k]) / len(O[name, fam, k]):+.2f} (n={len(O[name, fam, k])})"
                                                              for k in ("counters", "latch") if (name, fam, k) in O))
