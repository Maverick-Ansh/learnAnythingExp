# Results log

Newest first. Intervals are paired bootstrap 95% over distinct rule graphs unless noted. Hardware: Kaggle 2x T4.
Held-out splits (`held_combo`, `held_family` T) have not been opened by any experiment below.

## E3d · Does RL on task success help once the Architect reads evidence? (GPU, 2026-12-23, half finished)

**Not shown.** 60 RL steps from the second warm start, on 1200 worlds it never saw, scored on the same 120 development worlds.

| Architect, best of 9 + robust | Win |
|---|---|
| Second warm start | 0.742 [0.667, 0.812] |
| + RL, reward = prediction and task success (`joint`) | 0.762 [0.688, 0.838] |
| + RL, reward = prediction only (`pred`) | trained, **not scored yet** |

- joint - warm start: **+0.021 [-0.029, 0.075]**. The bar was +0.05 with a lower bound above 0, so it fails. The upper bound
  is above +0.05, so by the registered rule it is not dropped either: it is inconclusive.
- Against the rule library: -0.025 [-0.096, 0.046], still level.
- The second registered comparison, joint - pred, needs `eval_pred0_sft2_dev2_seek_on.json`. If it is missing, rerun
  `python -m experiments.e3_rl eval --model pred0_sft2 --split dev2` (about 15 minutes) with the adapter from Hugging Face.

## E3c · Teaching the Architect to read the evidence (GPU, 2026-12-23)

**Passed both registered bars.** The first warm start wrote the same kind of finish whatever the log said. The second one
got better logs (`seek_on`), 5950 training worlds instead of 1200, and objects renamed and reordered. Same 1.5B model,
1500 steps, 51 minutes on one T4. Both read the same new logs of 120 development worlds never trained on.

| Architect, best of 9 + robust | Win | Inventory | Latch | Evidence use |
|---|---|---|---|---|
| First warm start | 0.425 [0.342, 0.508] | 0.55 | 0.30 | 0.09 |
| **Second warm start** | **0.742 [0.667, 0.812]** | 0.83 | 0.66 | **0.57** |
| fitter + robust | 0.583 [0.500, 0.667] | | | |
| rule library + robust | 0.787 [0.717, 0.854] | 0.79 | 0.78 | |

- Win gain **+0.317 [0.212, 0.417]** (bar +0.10). Evidence use 0.57 (bar 0.30): the share of drafts that write a latch
  finish in latch worlds minus the share in inventory worlds.
- It now beats the untrained symbolic fitter (+0.158 [0.083, 0.237]) and is **level with the rule library**
  (-0.046 [-0.117, 0.025]). It has not beaten the library.
- Better logs, more worlds and shuffling were changed together, so their separate shares are unknown. The first warm
  start gained little from the better logs alone (about 0.47 on the old logs, 0.43 here, on different worlds).

## E5b · Let the failed proof choose the next experiment (CPU, 2026-12-23)

**Passed.** When a plan cannot be proved, some model that still fits the evidence breaks it. `prove` follows the plan
closest to a proof, so it runs into exactly that disagreement. 64 steps, 160 fresh worlds, 160 rule graphs.

| Explorer | Plans proved in every surviving model | Wins, library + robust | Proved but false |
|---|---|---|---|
| seek_on (E1c, no training knowledge) | 0.191 | 0.481 | 0 |
| seek_lib (win in one model drawn from the library) | 0.422 | 0.700 | 0 |
| **prove** (closest to a proof) | **0.566** | **0.791** | 0 |

- Registered comparison, prove - seek_lib: **+0.144 [0.044, 0.244]** (bar: +0.08, lower bound above 0).
- Wins: +0.091 [0.009, 0.175]. Inventory worlds +0.175 provable, latch worlds +0.113 [-0.037, 0.256], not settled alone.
- The step budget was changed from 128 to 64 after the 48-world pilot, before any fresh world, because both library
  explorers were near the ceiling at 128 (0.94 and 0.97). The advantage is for scarce experience.

## E5 · What is a proof in a learned world model worth? (CPU, 2026-12-23)

An agent proves a plan in its model, then runs it once in the real world with no replanning. 120 worlds, 240 tasks.

| Plan proved in | Claims made | True | Fatal |
|---|---|---|---|
| the single likeliest model | 204 | 138 (0.66 [0.58, 0.75]) | 39 |
| the nine likeliest models | 140 | 140 | 0 |
| **every model that fits the evidence** (exact) | 141 | **141** | 0 |
| every model, but the library lacks this kind of world | 14 of 120 | **0** | 14 |

- **A proof in one learned model is weak evidence. A proof over all surviving models was never wrong, as long as the
  truth was among them.** That condition held in all 120 worlds here because the library contains every building block.
- **When the assumption is false the proofs are worthless**: 0 of 14 true, all fatal. The evidence contradicted the wrong
  library outright in 50 of 60 such worlds, which is a usable alarm. The other 10 are where the false proofs come from.
- Better exploration buys proofs: the E1c explorer makes 141 of 240 tasks provable, the old one 68 (+0.304 [0.200, 0.400]).
- The library's own probabilities are not calibrated. Plans with a win mass of 0.18 really won 59% of the time.
- `lax/certify.py` was checked against brute force over every combination of programs.

## E4b · Can a frozen 9B name the missing concept? (GPU, 2026-12-23)

**No evidence that it helps, and it is clearly below a wider search.** Ornith-1.5-9B, brief reasoning, 4 drafts, numbers
tuned afterwards by search. 48 deep worlds, the same ones for every arm.

| Deep tier | Solved |
|---|---|
| 9B concept + refit | 0.167 [0.062, 0.271] |
| Another world's answer + refit | 0.125 [0.042, 0.229] |
| Random condition + refit | 0.104 [0.021, 0.188] |
| Registered enumerator | 0.188 [0.083, 0.312] |
| **Wider search** | **0.458** |

- Registered comparison, 9B - enumerator: -0.021 [-0.146, 0.104]. By the letter **inconclusive** (kill needed an upper bound
  under 0.10). Against the wider search: **-0.292 [-0.458, -0.104]**.
- Its answers are not reliably better than answers meant for a different world: +0.042 [-0.062, 0.146].
- It solved 4 worlds the wider search missed. None of those 4 answers explains its whole log: they are close approximations.
- **Harness caveat:** 146 of 368 drafts (40%) were rejected as unreadable, so this measures model plus format.
- Scope: one frozen 4-bit 9B with short reasoning. Larger or trained models are untested.

## E1c · Trying to win while exploring (CPU, 2026-12-23)

**Adopted.** The disagreement explorer never saw a success in more than half of its logs. `seek_on` spends half of its
decisions trying to win under one sampled model, following the plan while reality agrees. Same 128 steps.
Variant picked on the 48 clean development worlds; rule fixed and committed, then confirmed on 240 fresh worlds.

| Confirmation, 240 worlds | disagree | seek_on | Difference |
|---|---|---|---|
| Saw a success | 0.41 | 0.58 | +0.17 [0.09, 0.25] |
| Belief in the right kind of finish | 0.69 | 0.81 | +0.12 [0.08, 0.16] |
| **Win, fitter + robust (deciding)** | 0.352 | 0.571 | **+0.219 [0.138, 0.300]** |
| Win, rule library + robust | 0.679 | 0.792 | +0.113 [0.042, 0.183] |

42% of logs still contain no success, so exploration is still a limit.

## E3 · What RL changed in the small Architect (GPU, 2026-12-23) - stopped on development evidence

48 clean development worlds, one seed per reward. **Not the registered test**: `held_combo` was not opened.

| Architect (best of 9 + robust) | Win | Inventory worlds | Latch worlds |
|---|---|---|---|
| Warm start, no RL | 0.469 [0.344, 0.594] | 0.71 | 0.23 |
| RL on prediction | 0.333 [0.208, 0.458] | 0.48 | 0.19 |
| RL on task success | 0.417 [0.292, 0.552] | 0.81 | 0.02 |
| fitter + robust | 0.385 [0.250, 0.521] | 0.48 | 0.29 |
| **rule library + robust** | **0.688 [0.562, 0.812]** | 0.85 | 0.52 |

Task success - prediction: +0.083 [-0.052, 0.229], inconclusive. Neither RL arm beats the warm start.

**Why (`experiments/e3_diagnose.py`).** None of the three uses the evidence to decide what kind of finish it faces.

| Share of drafts that write a latch finish | in inventory worlds (wrong) | in latch worlds (right) |
|---|---|---|
| Warm start | 0.37 | 0.32 |
| RL on prediction | 0.54 | 0.49 |
| RL on task success | 0.11 | 0.11 |

RL moved a guess; it did not teach reading. On warm-start drafts the task-success reward does favour the right kind in
both world types (latch: -0.52 in inventory worlds, +0.53 in latch worlds, in standard deviations), so the reward was
informative and the policy could not condition on the log. Which way each arm drifted may be chance: one seed each.
Part of the fault is the log: it settles the kind of finish in only 20 of 48 worlds.

A third arm (prediction reward balanced over endings) was stopped by hand at step 1, because it started from the same warm
start. Next: E3c, a second warm start on `seek_on` logs, with its bar registered in `experiments/e3_rl.py`.

## E4b rivals · How far does search alone get on missing concepts? (CPU, 2026-12-23)

Written before any LLM answer existed. One object works or not under a hidden condition over history that r0, r1 and b
cannot explain. 92 worlds, 80-step logs. Solved = at least 98% balanced accuracy on 400 fresh steps.

| Tier | Registered enumerator | Wider search |
|---|---|---|
| menu (24) | 0.79 | 0.79 |
| enum (20) | 0.80 | 0.80 |
| **deep (48)** | 0.19 [0.08, 0.31] | **0.46 [0.31, 0.60]** |

The registered rival cannot express most deep concepts, so beating it alone would say little. The wider search always
finds some explanation of the log. Its misses are wrong choices among explanations that fit, which is where a sense of
what is plausible could help. **An LLM that proposes concepts should be judged against 0.46 on the deep tier.**

## E4a · Can short logs reveal a hidden, persistent state? (CPU, 2026-12-23)

**Yes, given the right state language.** Each entity has one hidden bit changed by three unknown event tables. Evidence
is 16 six-event histories on two entities. The test is five entities, in pairs that share recent events but end
differently, so memoryless methods score 0.50. Astra's design, implemented twice independently with the same result.

| Seeds | Accuracy | Complete |
|---|---|---|
| 0-99 (pilot) | 0.909 | 100/100 |
| 100-199 (replication) | 0.919 | 100/100 |

Bar was 0.80 with at least 90 complete. The solver enumerates 3136 candidates and is TOLD that a hidden bit exists.
This shows the information is there. It does not show that any agent can invent the hidden bit.

## Corrections from Astra's audit (2026-12-23)

Each was reproduced independently before being accepted.

- **Split leak.** `split()` hashes a switch's channel even when the switch ignores it, so worlds with the same behaviour
  could land in different splits (618 of 6303 behaviours). `World.meaning()` now compares what tiles do, and frozen
  manifests admit only worlds whose meaning appears in no training or library world. Of the 48 development worlds used
  so far, 35 are clean. On those: warm-started Architect 0.486, fitter 0.343, library 0.743, so conclusions hold.
- **Reward noise.** Candidates for one world were graded on different random prediction probes. Both first RL runs were
  stopped at step ~11 and restarted with an exhaustive test of all 108 contexts. The stopped logs are kept, labelled.
- **E3b `templates` row** silently used the library when no template fitted (7 of 48 worlds). Without that: 0.516, not 0.658.
- **E0 weighting.** +0.958 weights worlds equally. Weighted by distinct graph it is +0.941 [0.824, 1.000]. Still a pass.
- **Greedy scoring** replaced an unreadable greedy answer with a sampled one. No saved row was affected. Fixed.
- **E1b holds** under Astra's exhaustive fidelity test: task - prediction = +0.094 [0.029, 0.166].
- **Scope.** E2 and E2b show that this prompted, 4-bit Ornith-1.5-9B with short reasoning did not help here. They do not
  show that language models in general cannot.

## E3b · What does training knowledge buy WITHOUT a neural network? (CPU, 2026-12-23)

Written and run before any score of a trained Architect was seen. Development split, 48 worlds, 46 graphs.
The library counts each object rule in 2400 training worlds, keeps the ones that replay the evidence, and weights them
by frequency. It sees no held-out worlds.

| Model from the same exploration log | Win | Real effects predicted |
|---|---|---|
| fitter, committee (no training knowledge) | 0.380 [0.250, 0.511] | 0.83 |
| library, single best | 0.489 [0.348, 0.630] | 0.88 |
| **library, committee** | **0.766 [0.658, 0.875]** | 0.88 |
| whole-world templates, committee | 0.516 (corrected, was 0.658) | |

**This is the bar for any trained Architect on families I and L.** Beating only the plain fitter would show that training
data helps, not that a language model does. The library cannot contain rules that never occurred in training, so family T
(timed rules) is where a learned Architect could still earn its place.

## E2b · Can the frozen 9B at least CHOOSE well? (2026-12-23)

**No better than chance.** The fitter writes up to 8 rule sets that all replay the log; the Architect picks one. Same 80
worlds, candidates and scoring layouts as E1b.

| Pick | Win |
|---|---|
| simplest (default) | 0.113 [0.055, 0.178] |
| random (average over candidates) | 0.145 [0.093, 0.199] |
| **Ornith-1.5-9B, frozen** | **0.140 [0.072, 0.216]** |
| best of the 8 | 0.346 [0.243, 0.445] |

- pick - default = +0.027 [-0.027, 0.086]: fails the +0.10 bar. pick - random = -0.004 [-0.048, 0.044]: no signal, though
  the interval is slightly too wide for the registered kill (upper bound < +0.03).
- So E2's secondary hint, that the Architect has better instincts about win conditions, is **not supported**.
- No answer was cut off and letters were spread out, so this is not a parsing or position artifact.
- This is the untrained reference point for any selector trained with RL.

## E2 · Does an untrained 9B Architect beat the symbolic fitter? (Ornith-1.5-9B 4-bit, 2026-12-23)

**No. The registered kill condition is met.** 24 development worlds, 24 graphs, same exploration log for both, four short
drafts plus one repair, CPU planner for control.

| Model | Win | Real effects predicted |
|---|---|---|
| Architect, best draft | 0.188 [0.042, 0.354] | 0.69 |
| Architect, drafts as committee (primary) | 0.208 [0.062, 0.375] | 0.69 |
| fitter, single simplest model | 0.000 | 0.85 |
| fitter, committee | **0.396 [0.208, 0.583]** | 0.85 |
| Architect + fitter committee | 0.333 [0.167, 0.521] | |
| Architect's rules for another world | 0.021 | 0.11 |
| true rules | 1.000 | 1.00 |

- Primary, Architect - fitter (both committees) = **-0.188 [-0.333, -0.062]**. Bar was +0.08, kill below +0.02.
- Secondary: as single models the Architect wins more, +0.188 [0.042, 0.354], with LOWER prediction accuracy. Worth
  following up, not a headline: it is one of several secondary contrasts on 24 worlds.
- Syntax was a real cost: 36/96 free-form drafts were readable, 82/96 with grammar-constrained decoding. The first
  scoring rule would have given the Architect 0.042.
- Only 7/24 worlds ended with rules that replay the whole log, although the true rules always do.

## E0 · Can the Puppet use a perfect world model? (Qwen3.5-9B 4-bit, 2026-12-23)

**v1 failed, v2 passed.** Level 0, 24 worlds per version, one three-action goal each, bars set before any run.

- **v1 (0/24 with a perfect model, strict).** The Puppet ignored the prediction list and re-derived the rules from raw
  transitions until it hit the 1200-token cap. Unfinished answers would have made "oracle beats no model" look like
  truncation, so a forced final answer was added for every arm (Amendment 1), and the prompt was changed to put the
  model next to the target and say to check it first (Amendment 2). v2 used fresh worlds and the same bars.

| v2 arm (17 distinct graphs) | Win | Without the forced answer |
|---|---|---|
| perfect model, executed (list of predicted end states) | **24/24** | 23/24 |
| perfect model, as rule text only | 14/24 | 8/24 |
| no model, transitions only | 1/24 | 0/24 |
| another world's model, executed | 0/24 | 0/24 |
| CPU: brute-force synthesis / random plan | 0.96 / 0.03 | |

- perfect - none = +0.958 [0.875, 1.000]; perfect - wrong world = +1.000. Bar was +0.25 with a lower bound above 0. **Pass.**
- Running the symbolic model beats reading it: 24/24 vs 14/24 with identical rules.
- Limits: the task becomes a lookup once predictions are given, and brute force also solves it. This shows the Puppet
  can use a model, not that it is needed for choosing the plan.
- Level 0 Architect with open-ended thinking (Ornith-1.5-9B): 14/14 drafts used 6000 tokens without an answer. Stopped.
- Not done: rescoring the v1 answers with the forced ending. The server was shut down before it finished.

## E1b · Is there anything for a task reward to teach? (CPU, 2026-12-23)

80 development worlds, 73 rule graphs, 128 exploration steps. For each world, 8 rule sets that ALL replay the log
perfectly. Pick one, score it on two layouts not used for picking.

| Pick by | Win |
|---|---|
| simplicity (default) | 0.113 [0.055, 0.178] |
| hidden-transition fidelity | 0.236 [0.148, 0.331] |
| task success on 2 other layouts | 0.327 [0.230, 0.422] |
| joint 0.65 U + 0.35 P | 0.336 [0.237, 0.436] |
| best of the 8 (ceiling) | 0.346 [0.243, 0.445] |

task - fidelity = **+0.091 [0.025, 0.164]**. ceiling - default = +0.233 [0.144, 0.329], above the 0.10 gate.
These picks read the true world, so they bound what a reward could teach. They are not a trained agent.
Perfect *selection* stops at 0.35 while the true rules win 1.00: better *proposals* are worth more than better picking.

## E1 · Does choosing your own experiments help? (CPU, no LLM, 2026-12-23)

60 development worlds, 59 graphs. Same fitter and robust planner for all. Win = goal reached on a new layout, 16 steps.

| Explorer, 128 steps | Win | Real effects predicted |
|---|---|---|
| random | 0.017 [0.000, 0.042] | 0.25 |
| disagreement scores scrambled | 0.017 [0.000, 0.051] | 0.33 |
| coverage (least-tried object) | 0.191 [0.102, 0.292] | 0.43 |
| **disagreement** | **0.335 [0.229, 0.449]** | **0.84** |
| true rules | 1.000 | 1.00 |

- disagreement - random = +0.318 [0.208, 0.432]; minus scrambled = +0.318 [0.212, 0.432].
- disagreement - coverage = +0.144 [-0.008, 0.297]: **not settled**.
- The planned 32-step budget was a floor (every arm near 0), so the budget was raised to 128. Changed on development worlds only.
- Predicting 84% of effects gave 8% wins until the planner was made robust. The usual miss is the win condition: one
  win seen at r0=2, r1=1 is explained by a looser guard than the true one, and the agent arrives under-prepared.

