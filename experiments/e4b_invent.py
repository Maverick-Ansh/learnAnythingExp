"""E4b: can an LLM supply the concept that search is missing, if search then fits the numbers?

One object WORKS or not depending on a hidden condition over history that the current vocabulary (r0, r1, b) cannot
explain. The Architect (frozen Ornith-1.5-9B, brief reasoning, 4 drafts) proposes a condition; refit() keeps its
structure and tries other constants and its negation on the SAME log. Score = balanced accuracy of the resulting
explanation on 400 fresh steps of the same world. Solved = accuracy >= 0.98.

Registered before the first LLM call. Primary: solved(arch+fit) - solved(enum_full) on the DEEP tier (48 worlds), where
the enumerator's space (one comparison of up to two atoms, or two simple comparisons joined) does not reach.
  pass >= +0.15 with 95% lower bound > 0        kill if the upper bound < +0.10
Controls: `random+fit` (random enumerator conditions) and `shuffled+fit` (the Architect's answers for another world,
names mapped by position) get the same refit, so any gain from refitting alone shows up there.
Limit known in advance: a deeper enumerator would reach some deep kinds. This tests a frozen LLM against this search.
"""
import argparse
import json
import os
import random
import re

from lax.concept_search import enumerate_fits, menu_fits, refit, simple_conditions, vote
from lax.concepts import KINDS, NEVER, Reject, parse, rows, sample
from lax.llm import Log, chat, force

PROMPT = """You are working out how an unfamiliar object behaves. The names are made up and mean nothing.

Each time the player activates the object "{z}", it either WORKS or does NOTHING. This depends on a hidden condition
that may involve the past. Simple tests on the visible values r0, r1 and b have already been tried and cannot explain it.

Each row is one use of "{z}", in time order, with the situation just BEFORE that use:
  step    time step            last     the object activated most recently (- if none)
  count   how many times each object had been activated so far (self = {z})
  since   how many steps ago each object was last activated (. = never)

{table}

Find the condition under which it WORKS. Think about what kinds of mechanism a designer might build: things that
charge up, run out, cool down, alternate, need a certain order, or compare two amounts. Check your idea against
several rows of BOTH kinds before you answer. Exact numbers matter less than the right idea: they will be tuned later.

Write the condition with only these parts: count(x), since(x), last, step, r0, r1, b, integers, + - * %, comparisons,
and, or, not. Use object names as they appear above, or self. Never activated means since(x) = 99.
Reason in at most ten short lines, then finish with one line in this form:
CONDITION: your condition"""


def table(w, log):
    obj = w.names[1:]
    out = ["result  | step last | count: self " + " ".join(obj) + " | since: self " + " ".join(obj) + " | r0 r1 b"]
    for h, y in rows(log):
        since = [str(h["step"] - h["seen"][o]) if o in h["seen"] else "." for o in w.names]
        out.append(f"{'WORKS  ' if y else 'NOTHING'} | {h['step']} {h['last'] or '-'} | " + " ".join(str(h["count"].get(o, 0)) for o in w.names)
                   + " | " + " ".join(since) + f" | {h['r0']} {h['r1']} {h['b']}")
    return "\n".join(out)


def clean(text):
    m = re.findall(r"CONDITION:\**\s*`?([^`\n]+)", text)
    return m[-1].strip().rstrip(".*") if m else None


def draft(x, k):
    p = PROMPT.format(z=x["w"].names[0], table=table(x["w"], x["log"]))
    r = chat("architect", p, max_tokens=900, temperature=0.8, seed=k, think=False)
    c, late = clean(r["text"]), False
    if not c:
        late, c = True, force("architect", p, r["text"], "\n\nCONDITION:", r" [^\n`]{3,120}\n", max_tokens=60)["text"].strip()
    row = {**r, "condition": c, "forced": late, "reject": None}
    try:
        parse(c.replace(x["w"].names[0], "self"), x["w"].names)
    except Reject as e:
        row["reject"] = str(e)
    return row


def fitted(texts, names, data):
    """Refit each proposal, then keep every one that explains the log, or the least wrong one."""
    R = sorted((refit(parse(t, names), data) for t in texts), key=lambda r: r[:2])
    return [r[2] for r in R if r[0] == 0] or [r[2] for r in R[:1]], bool(R and R[0][0] == 0)


def boot(v, n=4000):
    rng = random.Random(0)
    b = sorted(sum(rng.choices(v, k=len(v))) / len(v) for _ in range(n))
    return [round(sum(v) / len(v), 3), round(b[int(.025 * n)], 3), round(b[int(.975 * n)], 3)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--deep", type=int, default=12, help="worlds per deep kind")
    ap.add_argument("--other", type=int, default=4, help="worlds per menu/enum kind")
    ap.add_argument("--steps", type=int, default=80)
    ap.add_argument("--drafts", type=int, default=4)
    ap.add_argument("--out", default="results/e4b")
    a = ap.parse_args()
    X = []
    for kind, (tier, _) in KINDS.items():
        for i in range(a.deep if tier == "deep" else a.other):
            rng = random.Random(f"e4b-llm-{kind}-{i}")
            w, log = sample(rng, kind, a.steps)
            X.append(dict(id=f"{kind}-{i}", w=w, log=log, data=rows(log), test=rows(w.play(rng, 400)), rng=rng))
    log = Log(f"{a.out}/calls.jsonl")
    log.run([(f"{k}/{x['id']}", (x, k)) for k in range(a.drafts) for x in X], draft, workers=16)
    got = {x["id"]: [log.done[f"{k}/{x['id']}"] for k in range(a.drafts)] for x in X}

    def texts(x):
        return [r["condition"].replace(x["w"].names[0], "self") for r in got[x["id"]] if not r["reject"]]
    out = []
    for j, x in enumerate(X):
        w, d, t, r = x["w"], x["data"], x["test"], x["rng"]
        y = X[(j + 17) % len(X)]
        moved = [re.sub("|".join(y["w"].names), lambda m: w.names[y["w"].names.index(m[0])], s) for s in texts(y)]
        moved = [m.replace(w.names[0], "self") for m in moved]
        mine, explained = fitted(texts(x), w.names, d) if texts(x) else ([], False)
        enum, _ = enumerate_fits(w.names, d)
        space = [c for _, c in simple_conditions(w.names)]
        arms = {"arch_raw": texts(x)[:1], "arch+fit": mine, "random+fit": fitted(r.sample(space, a.drafts), w.names, d)[0],
                "shuffled+fit": fitted(moved, w.names, d)[0] if moved else [], "menu": menu_fits(w.names, d), "enum_full": enum,
                "arch else enum": mine if explained else enum or mine, "oracle": [w.rule]}
        out.append({"id": x["id"], "kind": w.kind, "tier": w.tier, "rule": w.rule, "explained": explained,
                    "acc": {n: vote(v, w.names, t, random.Random(0)) for n, v in arms.items()}, "proposals": texts(x)})
    json.dump(out, open(f"{a.out}/scores.json", "w"), indent=1)
    R = [r for g in got.values() for r in g]
    print(f"{len(X)} worlds, {len(R)} drafts: rejected {sum(bool(r['reject']) for r in R)}, forced {sum(r['forced'] for r in R)}, "
          f"mean tokens {sum(r['out'] for r in R) / len(R):.0f}, log fully explained after refit {sum(r['explained'] for r in out)}")
    for tier in ("menu", "enum", "deep"):
        Q = [r for r in out if r["tier"] == tier]
        print(f"-- {tier} ({len(Q)} worlds): solved | mean accuracy")
        for n in Q[0]["acc"]:
            print(f"   {n:15s} {boot([float(r['acc'][n] >= .98) for r in Q])} | {sum(r['acc'][n] for r in Q) / len(Q):.3f}")
    D = [r for r in out if r["tier"] == "deep"]
    for n in ("enum_full", "random+fit", "shuffled+fit"):
        d = boot([float(r["acc"]["arch+fit"] >= .98) - float(r["acc"][n] >= .98) for r in D])
        v = "" if n != "enum_full" else "  -> " + ("PASS" if d[0] >= .15 and d[1] > 0 else "KILL" if d[2] < .10 else "INCONCLUSIVE")
        print(f"deep: arch+fit - {n}: {d}{v}")
    for k in KINDS:
        Q = [r for r in out if r["kind"] == k]
        print(f"   {k:12s} arch+fit {sum(r['acc']['arch+fit'] >= .98 for r in Q)}/{len(Q)}  enum {sum(r['acc']['enum_full'] >= .98 for r in Q)}/{len(Q)}")


if __name__ == "__main__":
    os.environ.setdefault("LAE_MARKS", "8,16,32")
    main()
