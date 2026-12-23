# Learning an executable model that another agent can use

**Scope, 23 December 2026.** This is a targeted review of 35 papers, ordered by topic and approximately newest first within each topic. I opened primary sources, reading selected methods, results or evaluation sections as well as abstracts, except where marked **abstract only** or **project page**. Numbers are author reports, often from preprints. None is a replication on this hardware. Public ARC results differ in harness, model, budget and revision. They cannot be read as a single leaderboard. December coverage is necessarily partial.

**The closest overlap is substantial.** Tycho already separates the actor and model builder. Harness-R1 trains a separate code editor on improvement in a frozen agent. B-Skill uses paired executions. GameCWM distillation applies RL to simulator generation. The useful question left is whether rewarding a small model for a frozen actor's performance on fresh instances changes which *dynamics* it learns from costly experiments, compared with rewarding prediction alone. See the [registered comparisons](RESEARCH_PLAN.md).

## Discovering dynamics through programs

1. [Schema — Discovering Unknown Environments via Agentic Program Induction](https://arxiv.org/pdf/2609.39140) (Sep 2026, §4). A persistent program workspace connects replay checks, planning and monitored execution, raising Fable 5 from 58.7% to 99.2% relative human action efficiency (RHAE) on 25 public ARC-AGI-3 games. Give the actor a reproducible simulator interface and retain a prose-memory control.

2. [Twin — Playing an Unknown Game with a Test-Time Digital Twin](https://arxiv.org/pdf/2608.14490) (Aug 2026, Dec revision). A coding agent repairs a simulator against every previous observation before acting, clearing 179/183 levels and scoring 93.3% versus 61.1% in a general coding harness. Keep each contradiction as a regression test and measure unseen transitions separately because replay can be memorized.

3. [Tycho — Active Abstraction with Programmatic World Models for ARC-AGI-3](https://arxiv.org/pdf/2607.28287) (Jul 2026, Nov revision, orchestration comparison). An actor can request a builder, maintain its own program or bypass modeling. In one Opus 4.8 public run, delegation scored 88.49 RHAE against automatic repair's 83.07 despite better replay under repair, and the revised stronger-model runs approached saturation, so test the decision value of a model under tightly matched budgets.

4. [OPINE-World](https://arxiv.org/pdf/2607.01531) (Jul 2026). A revisable ontology of objects, unresolved interactions and explanatory hypotheses directs experiments and program repair, reaching 84.3% RHAE with GPT-5.5 high on public ARC-AGI-3. Use uncertainty to choose which interactions to try and disclose that our explicit object representation removes part of their problem.

5. [PatchWorld — Gradient-Free Optimization of Executable World Models](https://arxiv.org/pdf/2605.30880) (May 2026, Algorithm 1). Contrasting action outcomes, validating parsers and replaying repairs on separate data yield 0.795 held-out macro token F1 across ten interfaces. Their separation of observation fidelity from useful control motivates a changed-field metric and an independent real-task score.

6. [Baba in Wonderland](https://arxiv.org/pdf/2605.16725) (May 2026, Table 1). Alice identifies repairs that break old successes and uses these conflicts to select counterexamples and explore. On regular levels with misleading labels, balanced one-step accuracy was 0.951 versus WorldCoder's 0.260, with 94 versus 57.6 mean calls, so randomize semantics and count calls as well as steps.

7. [Learning Abstractions for Hierarchical Planning in Program-Synthesis Agents](https://arxiv.org/pdf/2602.00929) (Feb 2026, TheoryCoder-2). The agent learns reusable high-level operators in context alongside low-level programs and applies them to BabyAI, MiniHack and VGDL tasks. Compare learned operators with a supplied movement library and keep the dependence on structured object observations explicit.

8. [Agent2World](https://arxiv.org/pdf/2512.22336) (Dec 2025). A researcher, developer and adaptive testers generate and check PDDL or code models, with supervised training on these trajectories yielding a reported 30.95% relative improvement. Include supervised imitation of accepted edits as a serious alternative to RL and withhold the true specification.

9. [One Life to Learn](https://arxiv.org/pdf/2510.12088) (Oct 2025). OneLife fits probabilistic precondition–effect laws only when relevant during unguided Crafter-OO exploration and wins 16 of 23 scenario comparisons against its baseline. Count real actions including failures, score rare applicable events separately and disclose our resets.

10. [PoE-World](https://arxiv.org/pdf/2505.10819) (May 2025, Table 1). Exponentially weighted program experts compose stochastic dynamics, with demonstration-initialized planning scoring 100 on both tested Montezuma variants versus 0 for WorldCoder in that setup. Preserve multiple explanations of a sparse interaction and test whether their disagreements predict real errors.

11. [Synthesizing world models for bilevel planning](https://arxiv.org/pdf/2503.20124) (Mar 2025, TheoryCoder). Supplied abstract actions such as navigation are grounded in an LLM-induced Python model for lower-level planning. Expose generic search operations to every arm and measure how much the supplied abstraction solves alone.

12. [Generating Code World Models with Large Language Models Guided by Monte Carlo Tree Search](https://arxiv.org/pdf/2405.15383) (May 2024). GIF-MCTS allocates search among generating, improving and fixing models on a benchmark with 18 RL environments, descriptions and trajectories. Count every repair and compare with equally many independent proposals to isolate search quality.

13. [WorldCoder](https://arxiv.org/pdf/2402.12275) (Feb 2024, §§2–3). A synthesized transition and reward program must explain experience while allowing a planner to find a promising solution, with the authors acknowledging familiarity with Sokoban. Use real counterexamples and counterfactual mechanics to test how much comes from prior game knowledge.

## Learning a useful artifact through feedback

14. [B-Skill — Training an LLM to Generate Agent Skills Through Bayesian Updating](https://arxiv.org/pdf/2612.09352) (Dec 2026, Table 1). Paired executions on a source task update an SFT prior over skills, then RL trains a generator, with Qwen3-4B reaching 69.4% ALFWorld success versus 65.9% for D2Skill. Evaluate a frozen downstream model on new tasks sharing the rule graph to exclude source-task-specific advice.

15. [Harness-R1](https://arxiv.org/pdf/2608.02276) (Aug 2026, Eq. 1). A separate 9B engineer uses supervised initialization and online GRPO to edit executable runtime code, rewarded by paired reruns of a frozen agent on the same batch, raising Qwen3.5-9B average success from 44.3% to 53.6%. Restrict edits to dynamics and reserve fresh layouts for downstream reward to distinguish world learning from runtime patching.

16. [From Player to Master](https://arxiv.org/pdf/2606.08656) (Jun 2026, MEMOPILOT). A memory updater trained with multi-turn GRPO improves a frozen player, reporting Elo 1762 on limit Texas hold'em and 1590 on repeated rock–paper–scissors in its comparison pool. Preserve the frozen reader and test equal-budget natural-language memory.

17. [CODESKILL](https://arxiv.org/pdf/2605.25430) (May 2026, Sep revision). A policy builds and maintains a skill bank using rubric feedback and actual execution by a frozen coding agent, reporting +11.03 pass-rate points over no skills and +5.10 over the strongest prompt or memory comparator. Use a mechanical fidelity test in place of a subjective rubric and ablate the execution term.

18. [Distilling Game Code World Model Generation into Lightweight Large Language Models](https://arxiv.org/pdf/2605.24375) (May 2026, Tables 2–3). SFT plus GRPO on Qwen2.5-3B-Instruct improves held-out mean verification from 47.3% to 53.2% when translating supplied rules, but the semantics tier reaches only 14.4%. Score syntactic validity, transition fidelity and utility separately and test rules learned without descriptions.

19. [Absolute Zero](https://arxiv.org/pdf/2505.03335) (May 2025, §3). One model proposes executable reasoning tasks of productive difficulty and solves them with verifiable code feedback. Borrow the learnability criterion for world selection, keeping the true simulator and final test distribution independent of the proposer.

## Neurosymbolic representations

20. [Neurosymbolic Learning of Interpretable World Models](https://arxiv.org/pdf/2610.19955) (Oct 2026, §3). Concept-Grounded World Models use complete temporal-logic knowledge to supervise concepts and differentiate through goal satisfaction in two game domains. Enforce only public type and physics invariants, since supplying hidden laws would solve the induction problem.

21. [CASSANDRA](https://arxiv.org/pdf/2601.18620) (Jan 2026, Table 2). LLM-generated deterministic code works alongside a learned graphical model for uncertain variables, with MCTS plus CASSANDRA reporting 95% survival at day 50 in the theme-park simulator. Separate exact updates from uncertain guards and compare the learned component with empirical counts.

22. [WALL-E 2.0](https://arxiv.org/pdf/2504.15785) (Apr 2025). Action rules and knowledge and scene graphs become executable constraints for LLM model-predictive control, reaching 98% ALFWorld success after four iterations. Measure the value of executing a rule against presenting the same rule as text.

23. [WALL-E](https://arxiv.org/pdf/2410.07484) (Oct 2024). Induction, revision and pruning of corrective rules align a pretrained LLM with observed dynamics, reporting 95% ALFWorld success after six iterations. Compare each edit with the previous model on a common replay buffer to expose regressions.

## Interactive discovery and experiment design

24. [DiG-bench — Discovery in Games](https://arxiv.org/pdf/2608.12593) (Aug 2026, Table 1). Seventy string-based games across seven tiers hide both transformations and objectives, with 21 games public and every game solved by at least one human on their first attempt. Use fresh layouts to challenge a putative rule, while disclosing when our goal is supplied.

25. [Playing ZendoWorld](https://arxiv.org/pdf/2607.08233) (Jul 2026, Nov revision). Active scene construction tests latent logical rules, and VLM-generated experiments conveyed less information than random scenes under the authors' metric. Compare with uniform random and systematic coverage under equal interaction budgets and score predictions beyond observed examples.

26. [Benchmarking World-Model Learning with Environment-Level Queries](https://proceedings.mlr.press/v306/warrier26a.html) (2026 proceedings, **abstract only**). WorldTest instantiates AutumnBench with 43 worlds, 129 queries and 517 human participants, testing consequences such as reachability and interventions beyond individual transitions. Include counterfactual pairs and a multi-step consequence test even when the actor wins.

27. [ARC-AGI-3 technical report](https://arxiv.org/pdf/2603.24621) (Mar 2026). Unfamiliar interactive environments require inferring dynamics and objectives, with action efficiency measured against first-time humans. The initial report's below-1% AI score is historical, so copy the explicit interaction accounting and avoid extrapolating public-game scores to private evaluation.

28. [BoxingGym](https://arxiv.org/pdf/2501.01540) (Jan 2025). Ten probabilistic environments support expected information gain and a second agent's predictions given the first agent's explanation. Score both experiments and communication, and call finite-committee disagreement a proxy unless the hypotheses are a calibrated posterior.

29. [Planning to Explore via Self-Supervised World Models](https://arxiv.org/pdf/2005.05960) (May 2020, Algorithm 1). Plan2Explore optimizes anticipated disagreement of learned predictors before receiving downstream tasks. Plan short paths to diagnostic interactions and measure errors on physical transitions because ensemble diversity alone can be misleading.

## Adaptation, libraries and curriculum

30. [Meta-RL Induces Exploration in Language Agents](https://arxiv.org/pdf/2512.16848) (Dec 2025). LAMER optimizes across episodes and adapts through in-context reflection, reporting gains of 11%, 14% and 19% on Sokoban, MineSweeper and WebShop. Keep exploration and later exploitation linked by one fixed rule graph, then reset memory at the next graph.

31. [Voyager](https://voyager.minedojo.org/) (May 2023, **project page**, including methods and examples). An automatic curriculum and feedback-driven code generation accumulate reusable Minecraft skills, yielding 3.3× as many unique items and up to 15.3× faster milestone acquisition. Store parameterized procedures separately from claims about physics and test transfer after renaming.

32. [In-context Reinforcement Learning with Algorithm Distillation](https://arxiv.org/pdf/2210.14215) (Oct 2022, Algorithm 1). A causal transformer predicts actions from entire histories of a learning algorithm and can improve across episodes without online weight changes. Include a raw-history Puppet with the same observations so implicit adaptation has a chance.

33. [Human-Level Reinforcement Learning through Theory-Based Modeling, Exploration, and Planning](https://arxiv.org/pdf/2107.12544) (Jul 2021). EMPA infers game-engine programs using Bayesian updating and plans object interactions across 90 Atari-style games. Compare against a strong symbolic learner with a disclosed vocabulary and explicitly measure the benefit of that prior.

34. [Emergent Complexity and Zero-shot Transfer via Unsupervised Environment Design](https://arxiv.org/pdf/2012.02096) (Dec 2020). PAIRED rewards a designer by the return difference between an antagonist and a protagonist, favoring solvable challenges. Use a reference solver to screen impossible worlds and keep the test sampler independent of training regret.

35. [DreamCoder](https://arxiv.org/pdf/2006.08381) (Jun 2020). Wake–sleep learning alternates solving tasks, compressing solutions into a program library and training a recognition model on replay and imagined examples. Charge for the library itself, test transferred templates on new combinations and shuffle retrieval as a control.

## Local evidence and scope

The [earlier AgenticWorldModel report](https://raw.githubusercontent.com/Maverick-Ansh/AgenticWorldModel/main/REPORT.md) is project evidence outside the 35 papers. A static schedule scored 0.312, a full model sweep 0.414 and gated LLM proposals 0.300 on that project's normalized scale. Parse failures, imagined gains and shuffled-feature results justify scoring all attempts, evaluating in the real simulator and measuring the marginal value of each component. Its effect sizes and noise floor do not transfer to these worlds.

No study here establishes that a small RL-tuned generator will beat a strong symbolic fitter in this setting. Faster hardware, explicit rule descriptions, known object ontologies, extensive demonstrations and frontier inference budgets change the task substantially. The [research plan](RESEARCH_PLAN.md) treats these as hypotheses and keeps an inexpensive stopping rule.
