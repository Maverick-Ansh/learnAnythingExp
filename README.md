# learnAnythingExp

Drop an agent into an environment it has never seen; it should work out the rules, write them down as an
executable **symbolic world model (SWM)**, and use that model to become good at the environment.

- **Architect**: an LLM that writes and revises the SWM (code) from logged experience.
- **Puppet**: an LLM that acts in the environment, using only what the SWM tells it.
- **Loop**: the Architect is rewarded when its model predicts unseen transitions *and* makes the Puppet succeed.

Status: day 0. See `docs/` for the literature review and research plan.
