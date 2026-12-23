# Results log

Newest first. Intervals are paired bootstrap 95% over distinct rule graphs unless noted. Hardware: Kaggle 2x T4.
Held-out splits (`held_combo`, `held_family` T) have not been opened by any experiment below.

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

