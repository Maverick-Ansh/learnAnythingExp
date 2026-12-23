"""E2: does an untrained 9B Architect write a better Level 1 world model than the symbolic fitter?

Both get the SAME log from the disagreement explorer on development worlds. The Architect writes rule lines
(lax/rules.py). Drafts are chosen by replay errors on the log only, never by the truth, then get one repair
round with up to three contradicted transitions. Control is the CPU planner, so this isolates model quality.

Registered before the first run. Primary: win(arch+robust) - win(fitter+robust), paired over rule graphs.
arch+robust is purely the Architect: its best draft plus its other drafts as the committee. `hybrid` also adds the
fitter's samples and is secondary, because the fitter could carry it.
  pass  >= +0.08 with the 95% lower bound > 0       kill  upper bound < +0.02
Controls: `shuffled` (rules written for another world, names mapped by position) and `oracle`.
Changed before the first run: open-ended thinking is off by default, because 13/13 Level 0 drafts spent 6000
thinking tokens without answering. The Architect reasons briefly in the open and gets four drafts instead of two.
Amendment 1 (after 16 drafts, before any score was computed): 11/16 drafts were rejected for syntax the rule
language lacks (r0<2, else). Every draft now keeps its reasoning and rewrites the block under a grammar constraint.
`arch_strict` keeps the original scoring.
Every unusable draft counts: a world with no valid draft is scored with an empty model.
"""
import argparse
import json
import os
import random
import re

from experiments.e1_cpu_pilot import ci, control, fidelity
from lax import rules
from lax.explore import explore, fit
from lax.gridworld import SWM, predict, sample_task
from lax.llm import Log, chat, force

PROMPT = """You are working out how an unfamiliar world works, from logged experiments only.

The world is a grid with six kinds of objects: {names}. The names mean nothing. The player has:
  r0, r1  two counters, always between 0 and 2 (they are clamped)
  b       a bit, 0 or 1
  t       a timer, 0 to 3, which drops by 1 every step unless something sets it
  y       0 while playing, 1 = win, 2 = loss
Standing on an object and pressing "activate" may change these values. Each kind of object has its own fixed
hidden rule, which may depend on the current values. Nothing else ever changes them, apart from the timer.

Experiments, grouped by object. Left: values before activating. Right: what changed.
{evidence}

Write the rules that explain ALL of these results and that you expect to hold for values not tried yet.
What matters most is knowing exactly when an object gives y=1 (win) and y=2 (loss). When the evidence leaves
a condition open, prefer the one that best fits how the other objects behave and what a designer would build.

Format, inside one ```rules block, one rule per line. For each object the first matching line applies:
```rules
abc: if r0>=1 and b==1 -> r0-=1, r1+=1
abc: -> flip b
def: -> r0+=1
ghi: -> nothing
```
Conditions use r0, r1, b, t with >=, == or <= and "and". Effects are: r0+=1, r1-=2, r0=0, flip b, t=3, y=1, y=2,
nothing, separated by commas. Write at most 14 lines, only for the objects listed above.

First go through the six objects, one or two short lines each: which values changed, and what condition separates
the cases. Then give the ```rules block and stop.{feedback}"""
REPAIR = """

Your previous rules were:
```rules
{prev}
```
They disagree with these logged results:
{bad}
Fix the rules without breaking what already worked. Reply with the complete corrected ```rules block."""
WRAP = """

You already thought about this. Your notes ended with:
{notes}

Do not think any further. Write only the final ```rules block now."""


THINK = False


def fields(f):
    return f"r0={f[0]} r1={f[1]} b={f[2]} t={f[3]}"


def change(pre, post):
    quiet = (*pre[:3], max(0, pre[3] - 1), pre[4])
    d = [f"{n}={b}" for n, a, b in zip(("r0", "r1", "b", "t", "y"), quiet, post) if a != b]
    return ", ".join(d) or "nothing"


def evidence(mem, w):
    act, out = w.ops.index(4), []
    for i, n in enumerate(w.names):
        rows = sorted(mem.rows(i, act))
        out.append(f"{n}:" + ("".join(f"\n  {fields(a)}  ->  {change(a, b)}" for a, b in rows) or "\n  (never activated)"))
    return "\n".join(out)


def errors(m, mem):
    return [(s, a, u) for s, a, u in mem.log if predict(m, mem.layout, s, a) != u]


def read(text, w):
    blocks = re.findall(r"```(?:rules)?\s*\n(.*?)```", text, flags=re.S)
    if not blocks:
        raise rules.Reject("no rules block")
    head = "actions: " + " ".join(f"{a}={('north', 'south', 'east', 'west', 'activate', 'wait')[o]}" for a, o in enumerate(w.ops))
    return blocks[-1].strip(), rules.parse(head + "\n" + blocks[-1], w.names)


def repair(x, prev):
    w, mem = x["w"], x["mem"]
    bad = errors(read("```rules\n" + prev + "\n```", w)[1], mem)
    return REPAIR.format(prev=prev, bad="\n".join(
        f"  {w.names[mem.layout.tile_at(s[0])]}: {fields(s[1:])}  ->  {change(s[1:], u[1:])}" for s, _, u in bad[:3]))


def draft(x, k, tokens, prev=None):
    w, mem, fb = x["w"], x["mem"], repair(x, prev) if prev else ""
    p = PROMPT.format(names=", ".join(w.names), evidence=evidence(mem, w), feedback=fb)
    r = chat("architect", p, max_tokens=tokens, temperature=0.6, seed=k, think=THINK)
    if "```" not in r["text"]:
        r2 = chat("architect", p + WRAP.format(notes=(r["reasoning"] + r["text"])[-3500:]), max_tokens=500, temperature=0.0, seed=k, think=False)
        r = {**r, "wrapped": True, "text": r2["text"], "out": r["out"] + r2["out"]}
    row = {**r, "reasoning": r["reasoning"][-1500:], "rules": None, "reject": None, "errors": len(mem.log)}
    try:
        row["rules"], m = read(r["text"], w)
        row["errors"] = len(errors(m, mem))
    except rules.Reject as e:
        row["rules"], row["reject"] = None, str(e)
    return row


def constrain(x, r, prev=None):
    """Same reasoning, but the rules block is decoded inside the rule grammar."""
    w, mem = x["w"], x["mem"]
    p = PROMPT.format(names=", ".join(w.names), evidence=evidence(mem, w), feedback="" if prev is None else repair(x, prev))
    notes = r["text"].split("```")[0].rstrip()
    q = force("architect", p, notes, "\n\n```rules\n", rules.grammar(w.names), max_tokens=420)
    row = {"out": q["out"], "rules": None, "reject": None, "errors": len(mem.log)}
    try:
        row["rules"], m = read("```rules\n" + q["text"].split("```")[0] + "\n```", w)
        row["errors"] = len(errors(m, mem))
    except rules.Reject as e:
        row["rules"], row["reject"] = None, str(e)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worlds", type=int, default=12, help="per family")
    ap.add_argument("--budget", type=int, default=128)
    ap.add_argument("--drafts", type=int, default=4)
    ap.add_argument("--tokens", type=int, default=1600)
    ap.add_argument("--think", action="store_true")
    ap.add_argument("--out", default="results/e2")
    a = ap.parse_args()
    global THINK
    THINK = a.think
    X = []
    for f in "IL":
        for i in range(a.worlds):
            rng = random.Random(f"e1-{i}-{f}-dev")
            w, disc, tests, _ = sample_task(rng, f, "dev")
            base = rng.randrange(10 ** 9)
            mem, _, _ = explore(lambda s, b, w=w, d=disc: w.step(d, s, b), disc, "disagree", random.Random(base), budget=a.budget)
            X.append(dict(id=f"{f}-{i}", w=w, tests=tests, mem=mem, base=base))
    log = Log(f"{a.out}/calls.jsonl")
    log.run([(f"d{k}/{x['id']}", (x, k, a.tokens)) for k in range(a.drafts) for x in X], draft, workers=16)

    keys = [f"d{k}" for k in range(a.drafts)]
    log.run([(f"c{k}/{x['id']}", (x, log.done[f"{k}/{x['id']}"])) for k in keys for x in X], constrain, workers=16)

    def best(x, stages):
        rows = [log.done[f"{k}/{x['id']}"] for k in stages if f"{k}/{x['id']}" in log.done]
        ok = [r for r in rows if r["rules"]]
        return min(ok, key=lambda r: (r["errors"], len(r["rules"]))) if ok else None
    con = [f"c{k}" for k in keys]
    todo = [x for x in X if (b := best(x, con)) and b["errors"]]
    prev = {x["id"]: best(x, con)["rules"] for x in todo}
    log.run([(f"fix/{x['id']}", (x, 9, a.tokens, prev[x["id"]])) for x in todo], draft, workers=16)
    log.run([(f"cfix/{x['id']}", (x, log.done[f"fix/{x['id']}"], prev[x["id"]])) for x in todo], constrain, workers=16)
    final = con + ["cfix"]

    def model(x, r):
        return read("```rules\n" + r["rules"] + "\n```", x["w"])[1] if r and r["rules"] else SWM(x["w"].ops, ())
    out = []
    for j, x in enumerate(X):
        r, w, y = random.Random(x["base"]), x["w"], X[(j + 1) % a.worlds + (j // a.worlds) * a.worlds]
        arch, fitted = model(x, best(x, final)), fit(x["mem"], r, sample=False)
        samples = {fit(x["mem"], r, sample=True) for _ in range(12)}
        drafts = {model(x, log.done[f"{k}/{x['id']}"]) for k in con}
        arms = {"arch_strict": [model(x, best(x, keys))], "arch": [arch], "arch+robust": [arch, *drafts], "hybrid": [arch, *drafts, *samples], "fitter": [fitted],
                "fitter+robust": [fitted, *samples], "shuffled": [SWM(w.ops, model(y, best(y, final)).clauses)], "oracle": [w.oracle()]}
        rec = {"id": x["id"], "graph": w.canonical(), "win": {}, "fid": {}, "replay_errors": best(x, final)["errors"] if best(x, final) else None}
        for n, ms in arms.items():
            rec["win"][n] = sum(control(w, t, ms, random.Random(x["base"])) for t in x["tests"]) / len(x["tests"])
            rec["fid"][n] = fidelity(w, x["tests"], ms[0], random.Random(x["base"]))
        out.append(rec)
    json.dump(out, open(f"{a.out}/scores.json", "w"), indent=1)
    rows = list(log.done.values())
    for st in (keys, con):
        R = [log.done[f"{k}/{x['id']}"] for k in st for x in X]
        print(f"{st[0][:-1]}: usable {sum(bool(r['rules']) for r in R)}/{len(R)}, replay perfectly {sum(r['errors'] == 0 for r in R)}")
    print(f"{len(X)} worlds, {len({x['w'].canonical() for x in X})} graphs | drafts {len(rows)}, unusable {sum(not r['rules'] for r in rows)}, "
          f"ran out of thinking {sum(bool(r.get('wrapped')) for r in rows)}, mean tokens {sum(r['out'] for r in rows) / len(rows):.0f}, "
          f"worlds replaying perfectly {sum(r['replay_errors'] == 0 for r in out)}")
    for n in out[0]["win"]:
        print(f"{n:14s} win {ci(out, lambda r: r['win'][n])}  fid changed/unchanged {[round(sum(r['fid'][n][i] for r in out) / len(out), 3) for i in (0, 1)]}")
    for p, q in (("arch+robust", "fitter+robust"), ("hybrid", "fitter+robust"), ("arch", "fitter"), ("arch", "shuffled"), ("oracle", "arch+robust")):
        print(f"{p} - {q}: {ci(out, lambda r: r['win'][p] - r['win'][q])}")


if __name__ == "__main__":
    os.environ.setdefault("LAE_MARKS", "8,16,32")
    main()
