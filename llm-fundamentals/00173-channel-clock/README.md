# F173 · Can Cycle or Butterfly catch Dense in the same training time?

**Running · 29 December 2026** · [Plan](../tasks/00161-channel-clock.md) · [Live training curves](/home/user/data/research/llm-fundamentals/exp_00173/live.html)

Give fresh width 2,048 Cycle and Butterfly models the time it took [F166](../00166-channel-stories/README.md)
Dense to train for 20,000 updates on each of two paired seeds. Use the same GPU,
initial weights for each architecture and stream prefixes. Extend each seeded
permutation without replacement. Start fresh because the original runs finished
their learning rate decay and saved only the weights. Keep a 1,000-step warmup.
Anneal over the last 30% of each time budget. Check the final held-out loss
against the paired Dense control with the original +0.05 bits/byte tolerance.

[Admission passed](/home/user/data/research/llm-fundamentals/exp_00173/admit.log).
Both pilot models improved by at least 2.10 bits per byte on a repeated batch.
The run uses the driver in commit `410665a7`. Monitor the
[training log](/home/user/data/research/llm-fundamentals/exp_00173/run.log).
