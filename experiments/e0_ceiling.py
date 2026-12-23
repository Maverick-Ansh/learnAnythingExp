"""E0: can the Puppet exploit a PERFECT world model, and how good is an untrained Architect?

Pre-registered (Astra, before any run): on 24 fresh worlds (12 A, 12 B), success with oracle rollouts
minus success with (a) no model and (b) another world's model must each be >= 0.25 with a paired
bootstrap 95% lower bound above 0. If not, fix how the Puppet consumes models before training anything.

Amendment 1 (made after the `none` arm finished and before any model-based arm had): 24/24 `none` answers hit
the 1200-token cap without a plan, so the strict score measured truncation. Every answer without a plan, in every
arm, now gets one constrained continuation "PLAN: x y z". `win` uses it; `strict` keeps the original scoring.

Amendment 2: v1 FAILED the strict gate (0/24 with a perfect menu). The Puppet ignored the menu and re-derived the
rules from the transitions until it ran out of tokens. The registered response is to fix consumption, so prompt v2
puts start, target and model together and says, in EVERY arm, to check a supplied model before reasoning from
transitions. v2 is scored on fresh worlds (--seed0 100) against the same bars.

Arms, all with identical probes, start and goal:
  none         probes only
  oracle_menu  + endpoints predicted by the true rules          deranged_menu  + a same-family OTHER world's
  oracle_text  + the true rules in words, no rollouts            arch_menu      + the Architect's program
CPU arms: random plan, fixed cycle, brute-force synthesis, exhaustive planner on the true rules / Architect.
"""
import argparse
import json
import os
import random
import re

from lax import swm
from lax.llm import Log, chat, force
from lax.tritworld import (K, TRIPLES, endpoint_menu, rollout, rule_text, sample_goal, sample_probes,
                           sample_world, synthesize)

TASK = """You control a small machine. Its state is four numbers s[0], s[1], s[2], s[3], each 0, 1 or 2.
There are four actions, 0 to 3. Each action always applies the same hidden deterministic rule to the state.

Observed transitions, as [state before, action, state after]:
{probes}
"""
PUPPET = TASK + """{model}
Current state: {start}
Target state: {goal}

Choose exactly three actions that turn the current state into the target state exactly. They run in order,
with no feedback in between. Think briefly, then finish with one line in this form:
PLAN: x y z"""
PUPPET2 = TASK + """
Current state: {start}
Target state: {goal}
{model}
Choose exactly three actions that turn the current state into the target state exactly. They run in order,
with no feedback in between.

How to work: if a world model or rules are given above, use them first. With a list of predictions, find the
line whose predicted final state equals the target and use that line's plan. Only if there is no model, or it
does not contain the target, reason from the observed transitions. Be brief: at most a few short lines, then
finish with one line in this form:
PLAN: x y z"""
PROMPT = {"v1": PUPPET, "v2": PUPPET2}
VERSION = "v1"
MENU = """
A world model of this machine predicts where every three-action plan ends, starting from the current state.
Format: predicted final state <- plan.
{rows}
"""
TEXT = """
The rules of this machine (applied to the state before the action):
{rows}
"""
ARCHITECT = TASK + """
Work out the rule of each action and write it as a Python function that predicts the next state for ANY state,
including states not shown above. Use exactly this template, with one row per action and nothing else:

```python
def step(s, a):
    return (
        (s[0], s[1], s[2], s[3]),  # action 0
        (s[0], s[1], s[2], s[3]),  # action 1
        (s[0], s[1], s[2], s[3]),  # action 2
        (s[0], s[1], s[2], s[3]),  # action 3
    )[a]
```

Replace entries with expressions built only from s[0]..s[3], small integers, + - * and % 3. Every value must
stay in 0..2. The function must reproduce every observed transition.{feedback}"""


def make_world(seed, fam, split):
    rng = random.Random(f"e0-{seed}-{fam}-{split}")
    w = sample_world(rng, fam, split)
    other = sample_world(rng, fam, split)
    while other.canonical() == w.canonical():
        other = sample_world(rng, fam, split)
    s, g = sample_goal(rng, w)
    return dict(id=f"{split}-{fam}-{seed}", w=w, other=other, probes=sample_probes(rng, w), start=s, goal=g, rng=rng)


def show(probes):
    return "\n".join(json.dumps([list(s), a, list(t)]) for s, a, t in probes)


def menu(table, s):
    return MENU.format(rows="\n".join(f"{list(e)} <- {p[0]} {p[1]} {p[2]}" for e, p in endpoint_menu(table, s)))


def parse_plan(text):
    """Strict: the last PLAN line, or None. A failed parse is a loss, never a random plan."""
    m = re.findall(r"PLAN:\**\s*\[?([0-3])[\s,]+([0-3])[\s,]+([0-3])\b", text)
    return tuple(map(int, m[-1])) if m else None


def puppet_prompt(x, model_text):
    return PROMPT[VERSION].format(probes=show(x["probes"]), model=model_text, start=list(x["start"]), goal=list(x["goal"]))


def forced(x, model_text, partial):
    r = force("puppet", puppet_prompt(x, model_text), partial, "\n\nPLAN:", r" [0-3] [0-3] [0-3]")
    plan = parse_plan("PLAN:" + r["text"])
    return {**r, "plan": plan, "win": bool(plan) and rollout(x["w"].table(), x["start"], plan) == x["goal"]}


def puppet(x, model_text, seed):
    r = chat("puppet", puppet_prompt(x, model_text), max_tokens=1200, temperature=0.0, seed=seed, think=False)
    plan = parse_plan(r["text"])
    return {**r, "plan": plan, "win": bool(plan) and rollout(x["w"].table(), x["start"], plan) == x["goal"]}


def architect(x, k, max_tokens):
    """One draft from the probes. Selection between drafts uses probe fit only, never the truth."""
    r = chat("architect", ARCHITECT.format(probes=show(x["probes"]), feedback=""), max_tokens=max_tokens,
             temperature=0.7, seed=k, think=True)
    row = {**r, "code": None, "reject": None, "probe_errors": len(x["probes"])}
    try:
        row["code"] = swm.extract(r["text"])
        t = swm.compile_table(row["code"])
        row["probe_errors"] = len(swm.contradictions(t, x["probes"]))
        row.update(swm.score(t, x["w"].table(), x["probes"]))
    except swm.Reject as e:
        row["reject"] = str(e)
    return row


def ci(d, n=4000):
    rng = random.Random(0)
    b = sorted(sum(rng.choices(d, k=len(d))) / len(d) for _ in range(n))
    return [round(sum(d) / len(d), 3), round(b[int(.025 * n)], 3), round(b[int(.975 * n)], 3)]


def graph_ci(X, d):
    """Same contrast, resampling distinct rule graphs instead of worlds (relabelled worlds are not independent)."""
    g = {}
    for x, v in zip(X, d):
        g.setdefault(x["w"].canonical(), []).append(v)
    return ci([sum(v) / len(v) for v in g.values()]) + [f"{len(g)} graphs"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worlds", type=int, default=12, help="per family")
    ap.add_argument("--families", default="AB")
    ap.add_argument("--split", default="train")
    ap.add_argument("--drafts", type=int, default=4)
    ap.add_argument("--arch-tokens", type=int, default=6000)
    ap.add_argument("--stage", default="all", choices=["puppet", "architect", "all"])
    ap.add_argument("--out", default="results/e0")
    ap.add_argument("--prompt", default="v1", choices=list(PROMPT))
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--arms", default="none,oracle_menu,deranged_menu,oracle_text")
    a = ap.parse_args()
    global VERSION
    VERSION = a.prompt
    X = [make_world(i, f, a.split) for f in a.families for i in range(a.seed0, a.seed0 + a.worlds)]
    log = Log(f"{a.out}/calls.jsonl")
    wins, strict = {}, {}

    def arm(name, texts):
        rows = log.run([(f"{name}/{x['id']}", (x, t, 0)) for x, t in zip(X, texts)], puppet)
        cut = [(x, t, r) for x, t, r in zip(X, texts, rows) if r["plan"] is None]
        log.run([(f"forced/{r['key']}", (x, t, r["text"])) for x, t, r in cut], forced)
        strict[name] = sum(r["win"] for r in rows) / len(X)
        wins[name] = [log.done.get(f"forced/{r['key']}", r)["win"] for r in rows]
        print(f"{name:14s} win {sum(wins[name])}/{len(X)}  strict {strict[name]:.3f}  no plan in time {len(cut)}  "
              f"mean out tokens {sum(r['out'] for r in rows) / len(rows):.0f}", flush=True)

    summary = {"worlds": len(X), "split": a.split}
    if a.stage in ("architect", "all"):
        jobs = [(f"draft{k}/{x['id']}", (x, k, a.arch_tokens)) for k in range(a.drafts) for x in X]
        log.run(jobs, architect)
        D = {x["id"]: [log.done[f"draft{k}/{x['id']}"] for k in range(a.drafts)] for x in X}
        best = {i: min(d, key=lambda r: r["probe_errors"]) for i, d in D.items()}
        flat = [r for d in D.values() for r in d]
        summary["architect"] = {
            "usable_drafts": sum(r["code"] is not None and not r["reject"] for r in flat) / len(flat),
            "truncated": sum(r["finish"] == "length" for r in flat) / len(flat),
            "draft_exact_world": sum(r.get("actions_exact") == K for r in flat) / len(flat),
            "best_exact_world": sum(r.get("actions_exact") == K for r in best.values()) / len(X),
            "best_unseen_acc": sum(r.get("unseen_acc", 0) for r in best.values()) / len(X),
            "best_fits_all_probes": sum(r["probe_errors"] == 0 for r in best.values()) / len(X)}
        print(json.dumps(summary["architect"]), flush=True)
    if a.stage in ("puppet", "all"):
        texts = {"none": lambda x: "", "oracle_menu": lambda x: menu(x["w"].table(), x["start"]),
                 "deranged_menu": lambda x: menu(x["other"].table(), x["start"]),
                 "oracle_text": lambda x: TEXT.format(rows="\n".join(f"action {i}: {rule_text(r)}" for i, r in enumerate(x["w"].rules)))}
        for n in a.arms.split(","):
            arm(n, [texts[n](x) for x in X])
        for b in {"none", "deranged_menu"} & set(wins):
            d = [int(p) - int(q) for p, q in zip(wins["oracle_menu"], wins[b])]
            c = ci(d)
            summary[f"oracle_menu-{b}"] = {"diff_ci": c, "graph_ci": graph_ci(X, d), "pass": c[0] >= .25 and c[1] > 0}
    if a.stage == "all":
        tabs = [swm.compile_table(best[x["id"]]["code"]) if best[x["id"]]["code"] and not best[x["id"]]["reject"]
                else None for x in X]
        arm("arch_menu", [menu(t, x["start"]) if t else "" for t, x in zip(tabs, X)])

        def planner(t, x):
            m = dict(endpoint_menu(t, x["start"])) if t else {}
            return x["goal"] in m and rollout(x["w"].table(), x["start"], m[x["goal"]]) == x["goal"]
        wins["cpu_arch_planner"] = [planner(t, x) for t, x in zip(tabs, X)]
        for b in ("none", "deranged_menu"):
            summary[f"arch_menu-{b}"] = {"diff_ci": ci([int(p) - int(q) for p, q in zip(wins["arch_menu"], wins[b])])}
    rand, cyc, syn = [], [], []
    for x in X:
        T = x["w"].table()
        rand.append(sum(rollout(T, x["start"], p) == x["goal"] for p in TRIPLES) / 64)
        cyc.append(rollout(T, x["start"], (0, 1, 2)) == x["goal"])
        m = dict(endpoint_menu(synthesize(x["probes"], random.Random(0))[0], x["start"]))
        syn.append(x["goal"] in m and rollout(T, x["start"], m[x["goal"]]) == x["goal"])
    wins.update(cpu_random=rand, cpu_cycle=cyc, cpu_synth=syn)
    summary["strict"] = strict
    summary["win_rate"] = {k: round(sum(v) / len(v), 3) for k, v in wins.items()}
    os.makedirs(a.out, exist_ok=True)
    json.dump(summary, open(f"{a.out}/summary.json", "w"), indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
