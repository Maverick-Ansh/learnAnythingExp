"""E3b (CPU): the trained-knowledge symbolic baselines on the same keys and scoring layouts as `e3_rl eval`."""
import argparse
import json
import multiprocessing as mp
import os
import random

from lax.explore import fit
from lax.gridworld import SWM
from lax.library import committee
from lax.rewards import control, fidelity, world


def one(key):
    w, mem, lays = world(key)
    r, empty = random.Random(key), SWM(world(key)[0].ops, ())
    f = [fit(mem, r, sample=False), *{fit(mem, r, sample=True) for _ in range(12)}]
    lib, tmpl = committee(mem, r, joint=False), committee(mem, r, joint=True)
    arms = {"fitter": f[:1], "fitter+robust": f, "library": lib[:1], "library+robust": lib,
            "templates": tmpl[:1], "templates+robust": tmpl or lib, "oracle": [w.oracle()]}
    return {"key": key, "graph": w.canonical(), "explained": [bool(lib), bool(tmpl)],
            "win": {n: sum(control(w, t, m or [empty], random.Random(key)) for t in lays[4:]) / 2 for n, m in arms.items()},
            "fid": {n: fidelity(w, lays[4:], (m or [empty])[0], random.Random(key)) for n, m in arms.items()}}


if __name__ == "__main__":
    from experiments.e1_cpu_pilot import ci
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev")
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--final", action="store_true")
    a = ap.parse_args()
    if a.split.startswith("held") and not a.final:
        raise SystemExit("held splits are opened once, with --final")
    with mp.Pool(4) as pool:
        rows = pool.map(one, [f"{a.split}/{f}/{i}" for f in ("T" if a.split == "held_family" else "IL") for i in range(a.n)], chunksize=4)
    os.makedirs("results/e3", exist_ok=True)
    json.dump(rows, open(f"results/e3/library_{a.split}.json", "w"))
    print(f"{a.split}: {len(rows)} worlds, {len({r['graph'] for r in rows})} graphs; library explains "
          f"{sum(r['explained'][0] for r in rows)}, templates explain {sum(r['explained'][1] for r in rows)}")
    for n in rows[0]["win"]:
        print(f"{n:17s} win {ci(rows, lambda r: r['win'][n])}  fid {[round(sum(r['fid'][n][i] for r in rows) / len(rows), 3) for i in (0, 1)]}")
