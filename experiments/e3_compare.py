"""Apply E3's registered rules to saved evaluations: python -m experiments.e3_compare --split held_combo

Rows are paired by world key. Intervals resample distinct rule graphs. Written before any RL arm was evaluated.
"""
import argparse
import json
import os

from experiments.e1_cpu_pilot import ci

ap = argparse.ArgumentParser()
ap.add_argument("--split", default="dev")
ap.add_argument("--models", default="sft,pred0,joint0")
a = ap.parse_args()
W = {}
for m in a.models.split(","):
    p = f"results/e3/eval_{m}_{a.split}.json"
    if os.path.exists(p):
        W[m] = {r["key"]: r for r in json.load(open(p))}
lib = {r["key"]: r for r in json.load(open(f"results/e3/library_{a.split}.json"))}
keys = json.load(open(f"results/e3/manifest_{a.split}.json"))
missing = {m: [k for k in keys if k not in W[m]] for m in W} | {"library": [k for k in keys if k not in lib]}
if any(missing.values()):
    raise SystemExit(f"incomplete evaluation, no verdict: { {m: len(v) for m, v in missing.items()} }")
print(f"{a.split}: {len(keys)} worlds, {len({lib[k]['graph'] for k in keys})} graphs")
score = {f"{m} {n}": {k: W[m][k]["win"][n] for k in keys} for m in W for n in ("greedy", "best+robust")}
score |= {n: {k: lib[k]["win"][n] for k in keys} for n in ("fitter+robust", "library+robust", "oracle")}


def diff(x, y):
    return ci([{"graph": lib[k]["graph"], "d": score[x][k] - score[y][k]} for k in keys], lambda r: r["d"])


for n, v in score.items():
    m = n.split()[0]
    fid = [round(sum(W[m][k]["fid"]["greedy"][i] for k in keys) / len(keys), 3) for i in (0, 1)] if m in W else ""
    print(f"  {n:20s} win {ci([{'graph': lib[k]['graph'], 'd': v[k]} for k in keys], lambda r: r['d'])} {fid}")
for m in W:
    for o in ("fitter+robust", "library+robust"):
        print(f"  {m} - {o}: {diff(m + ' best+robust', o)}")
if {"pred0", "joint0"} <= set(W):
    d = diff("joint0 best+robust", "pred0 best+robust")
    verdict = "PASS" if d[0] >= .10 and d[1] > 0 else "KILL" if d[2] < .05 else "INCONCLUSIVE"
    print(f"  PRIMARY joint - pred: {d}  -> {verdict}" + ("" if a.split == "held_combo" else "  (development split: not the registered test)"))
    for m in ("pred0", "joint0"):
        print(f"  {m} - sft: {diff(m + ' best+robust', 'sft best+robust')}")
