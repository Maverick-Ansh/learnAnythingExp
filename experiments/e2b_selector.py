"""E2b: the symbolic fitter writes the candidates, the frozen 9B Architect only chooses.

Same 80 development worlds and candidates as E1b: up to 8 rule sets that all replay the log perfectly, shown in
a shuffled order. The Architect sees the log and the candidates, never a score. Its pick is scored on the same
two layouts E1b used, so the E1b rows (default 0.11, average pick 0.15, ceiling 0.35) are directly comparable.
Registered before running: pass if pick - default >= +0.10 AND pick - average > 0, both with lower bounds > 0.
Kill if the upper bound of pick - average is < +0.03.
"""
import json
import os
import random
import re

os.environ.setdefault("LAE_MARKS", "8,16,32")
from experiments.e1_cpu_pilot import ci, control  # noqa: E402
from experiments.e1b_reward_signal import candidates  # noqa: E402
from experiments.e2_architect import PROMPT, evidence  # noqa: E402
from lax import rules  # noqa: E402
from lax.llm import Log, chat, force  # noqa: E402

ASK = PROMPT.split("Write the rules that explain")[0] + """Eight or fewer candidate rule sets explain ALL of these results equally well. They differ only in what they claim
about values that were not tried. For each object the first matching line applies.

{cands}

Which candidate is most likely the true rule set? What matters most is the exact condition for y=1 (win) and y=2
(loss): think about what a designer would build, given how the other objects behave. Reason in a few short lines,
then finish with one line in this form:
ANSWER: letter"""


def pick(x):
    p = ASK.format(names=", ".join(x["w"].names), evidence=evidence(x["mem"], x["w"]), cands="\n\n".join(
        f"Candidate {L}:\n" + rules.render(x["C"][i], x["w"].names).split("\n", 1)[1] for L, i in zip("ABCDEFGH", x["order"])))
    r = chat("architect", p, max_tokens=700, temperature=0.0, seed=0, think=False)
    L = "ABCDEFGH"[:len(x["C"])]
    m = re.findall(rf"ANSWER:\**\s*([{L}])\b", r["text"])
    late = not m
    if late:
        m = [force("architect", p, r["text"], "\n\nANSWER:", rf" [{L}]")["text"].strip()]
    return {**r, "letter": m[-1], "choice": x["order"][L.index(m[-1])], "forced": late}


if __name__ == "__main__":
    X = []
    for f in "IL":
        for i in range(40):
            w, mem, lays, C = candidates(i, f, 128)
            test = [sum(control(w, t, [m], random.Random(i)) for t in lays[2:]) / 2 for m in C]
            order = list(range(len(C)))
            random.Random(f"order-{f}-{i}").shuffle(order)
            X.append(dict(id=f"{f}-{i}", w=w, mem=mem, C=C, test=test, order=order))
    R = Log("results/e2b/calls.jsonl").run([(x["id"], (x,)) for x in X], pick, workers=16)
    rows = [{"graph": x["w"].canonical(), "pick": x["test"][r["choice"]], "default": x["test"][0], "ceiling": max(x["test"]),
             "average": sum(x["test"]) / len(x["test"])} for x, r in zip(X, R)]
    out = {k: ci(rows, lambda r: r[k]) for k in ("default", "average", "pick", "ceiling")}
    out |= {f"pick - {q}": ci(rows, lambda r: r["pick"] - r[q]) for q in ("default", "average")}
    out |= {"forced": sum(r["forced"] for r in R), "chose_default": sum(r["choice"] == 0 for r in R),
            "letters": {L: sum(r["letter"] == L for r in R) for L in "ABCDEFGH"}}
    json.dump(out, open("results/e2b/summary.json", "w"), indent=1)
    print(json.dumps(out, indent=1))
