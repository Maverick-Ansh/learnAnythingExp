# Next decision · learn what to remember

**Open either held split now? No.** Finish the running arms as development pilots. No RL outcome was available for this audit. Retire I/L as the flagship. Keep it for regression tests and reward ablations.

## Verified on CPU or by inspection

| Finding | Evidence and consequence |
|---|---|
| Graph leakage | `lax/gridworld.py:107–109,155–174,186` hashes switch channel even when threshold and cost are zero. Dropping it matches 7/48 dev worlds to the 2,400 training rows, three to SFT alone (e.g. dev/I/16 and train/I/388). |
| Candidate-dependent prediction probes | `lax/rewards.py:43–45` passes control’s RNG into fidelity. Fallback consumes variable draws (`experiments/e1_cpu_pilot.py:39,51`). Nine dev/I/0 drafts produced three starting RNG states. |
| Greedy substitution | `lax/rewards.py:52–63` discards invalid drafts before indexing. Invalid greedy followed by valid dev/I/0 scored 1. No invalid greedy in saved SFT. |
| Mislabelled estimators | `experiments/e3b_library.py:18–22` substitutes the tile library on 7/48 template failures. Scoring abstention as zero gives 0.516 versus 0.658. E0’s +0.958 is world-weighted. Graph-weighted is +0.941 [0.824, 1.000] (`experiments/e0_ceiling.py:208`). |

E0 establishes endpoint lookup. Seven v2 graphs recur from v1. E1’s budget and planner changed on dev, and coverage remains competitive. E1b’s ceiling applies only to selecting one of those eight. E2 compares up to five Architect votes against thirteen fitter votes on 24 reused E1 worlds. E2b’s interval admits +0.044 over random. Neither establishes general LLM incapacity.

**The library’s lead survives matching.** It uses independent oracle labels and up to 13 distinct models (`lax/library.py:27,40`). Rebuilding from the exact 1,200 SFT targets recovered all 41 programs. Capping at nine like E3 (greedy plus eight, duplicates retained by E3) gave 0.788 versus 0.484, paired difference +0.304 [0.158, 0.457] using original graph IDs. All 48 logs uniquely determined action maps despite privileged injection (`experiments/e2_architect.py:91,106`). The vocabulary suffices for strong control. Whether SFT memorized it remains unknown.

## Interpretation and risks

E3 matches checkpoint, worlds, sampling seeds and invalid penalty. It tests adding task utility to this prediction objective. The RNG coupling adds noise of unknown direction. Standardization cannot equalize information. With constant wins and valid drafts, joint advantages nearly reproduce prediction’s. Log within-group win variation and advantage correlation. Training scores individual models while deployment votes across drafts. One seed’s graph interval omits training variance.

Uniform counters and bit with zero timer cover I/L’s activation domain. They ignore visitation frequency and dilute winning guards (`experiments/e1_cpu_pilot.py:61–72`). Exhaustively balancing changed/unchanged across all 108 contexts left E1b task minus prediction at +0.094 [0.029, 0.166]. Sampling alone cannot explain the gap. T’s winning precondition is never probed. T’s timer is built into the interpreter, fitter guards/writes and Architect syntax, absent from SFT targets and impossible for the closed library. Solvability forces the receiver near the converter. Treat T as a support diagnostic only.

**Before opening**, preserve original key generation. Exclude semantic siblings of train/dev including library data. Cluster by corrected IDs and freeze identical manifests, sizes and original bars. Reject missing keys instead of intersecting silently (`experiments/e3_compare.py:18–21`). Fix greedy scoring. Rerun both arms with independent fixed probes and per-layout seeds. Add a prediction arm balancing reachable terminal attempts, other changes and no-ops. Include live timers in T diagnostics. Keep the original runs separately labelled. Open combinations first, T last.

## Flagship · invent persistent fields

Test whether rewarding control teaches an Architect which hidden state to construct when identical observations require opposite actions. Train on switches in rooms and transfer to message routing on larger graphs. Both expose ordered interactions between named entities. Hide all persistent flags. For example, a transfer may flip the recipient’s flag only when the sender is armed. Pair histories ending in identical public states with opposite winning routes. Withhold whole update compositions and randomize names. Neither the library nor fitter can represent both outcomes from current observations.

From 128 logged steps, a 1.5B LoRA Architect emits bounded declarations, initializers, Boolean updates and outcome guards over global, node or edge fields. Replay chronologically, then simulate two public route options for a frozen 1.5B Puppet choosing one ID. Cache identical forecast menus. Supervise on synthetic source programs, then train only the Architect by group policy gradients with `R=.65U+.35P` versus `P`, invalid = −1. U measures actual wins on four fresh source tasks. P averages exact next-observation accuracy across event types on separate reachable trajectories. Freeze before transfer.

Compare SFT, prediction RL, the current fitter, recurrent raw-history policy, training-library retrieval and equal-time symbolic search over the same stateful language. Match logs and menus. Erase memory, shuffle forecasts, supply oracle fields and substitute deterministic choice. [AutumnSynth §2.2.4](https://riadas.github.io/files/Autumn_Beyond_Bayes_Workshop_Submission%20%282%29.pdf) already invents latent automata after predicate search fails. Here the Architect learns which fields to add from a second agent’s real wins, then transfers across domains.

Pre-register 128 unseen dynamics graphs, eight pairs each, two training seeds. Average seeds within graph. Pass at ≥10 points over prediction and ≥5 over strongest other baseline with positive paired 95% graph-bootstrap lower bounds and ≥10 lost on erasure. Kill if either advantage’s upper bound is below five points. Budget 8 aggregate T4-hours assuming four 60-update runs (eight logs × four drafts) at 40 seconds/update on parallel devices plus 5.3 GPU-hours for SFT, loading and evaluation. Reprice after five updates.

## CPU falsifier · can short logs identify transferable memory?

Python `Random(seed)`, seeds 0–99. Use `choice` over lexicographically ordered triples from 0–15 with some low bit set and some high bit clear. Zero all entity bits per history. Draw `op=randrange(3)`, then `i,j=sample(range(n),2)`. Set bit i to table op’s bit at index `2*z[i]+z[j]`. Filter triples on 16 six-event histories with two entities revealing only final `z[0]`. On five entities draw a shared three-event suffix then two independent nine-event prefixes. Keep opposite labels, 16 pairs within 256 attempts. Majority of survivors per history, half credit ties. Pilot scored 90.9% versus a 50% suffix ceiling. The replication gate required ≥80% and ≥90 complete seeds. Seeds 100–199 passed at 91.9% with all 100 complete. This establishes feasibility given the toy grammar. The Architect still has to discover the representation.
