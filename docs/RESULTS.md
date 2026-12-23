# Results log

Newest first. Intervals are paired bootstrap 95% over distinct rule graphs unless noted. Hardware: Kaggle 2x T4.
Held-out splits (`held_combo`, `held_family` T) have not been opened by any experiment below.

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

