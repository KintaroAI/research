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

## First observation, pending the second start and final checks

On seed 1461 Cycle ran 77,790 updates in 742.790 s versus 742.783 s
for Dense. The first open report reading was 0.74838 bits/byte and
16.65% error for Cycle versus 0.77571 and 17.27% for Dense. At 20k
updates F166 Cycle had scored 0.91881. This is a comparison of whole
training schedules, including different amounts of training data.

The two Butterfly runs reached 47,791 and 47,896 updates. Their
provisional open report losses of 0.76789 and 0.77170 were both
slightly below the historical controls. The second Cycle run is
in progress. All six final weights still need independent rescoring.
