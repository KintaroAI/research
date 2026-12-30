# F435 · Does training on longer ordinary text fix interrupted recall?

[F431](../00431-recsa-distance/README.md) tested adding unrelated
stories before or inside the prompt. The initial 4,096-position
counts differed greatly despite using identical filler. Separate
a lack of experience with longer contexts from a lack of training
to resume a story.

Require both [F433](../00433-recsa-backward/README.md) training
runs to pass terminal fidelity and F431 to replay. Start with
F420 at 800 updates, separately for Dense and Learned. Keep
F415 frozen poolers, 10,000-base rotary angles and F423 inference.

* **Short** uses four consecutive 1,024-position rows per step.
* **Long** uses the same 4,096 inputs and targets in one row.

Repeat in both readers. For 16,384 updates draw disjoint blocks
without replacement from F257 training using PCG64 seed 4351.
This continues on previously seen stories with 67,108,864 targets
per arm. Use ordinary next-word loss and F420's fresh AdamW, rate
.00005 with a 256-update linear warmup, flat through 13,312
and linear cooldown to .0000005. Measure the first 16,384 validation
targets at both lengths at 0, 512, 2,048, 8,192 and 16,384.
Score terminal models irrespective of intermediate performance.

## Outcomes

Use F431's 128 pairs at 1,024, 4,096 and 16,384, both Lead and Gap.
Recheck all 512 original pairs and visibility, plus the same
65,536 F415 open targets as 64 short rows and 16 long rows.
For long rows also report cost on the final quarter.

Primary for each attention rule is improvement **in Gap at 4,096**.
Require at least 32 strict wins out of 128, ten more than matched
Short and a positive lower 95% paired percentile bound. Require
Lead at 4,096 to retain 80% of Long's own 1,024 count. Ordinary
1,024 cost may worsen at most .03 bits versus Short, with at
least 90% of its 512 name wins. A point miss is negative. A
bound miss alone is inconclusive.

For a secondary claim of local recovery at 4,096 require .02
bits saved over Short on the last quarter and ten additional
Lead wins, with positive lower bounds. Use 5,000 paired draws
by complete window or story, seed 4352. At 16,384 diagnose
generalization only. Intervals describe panel variability.

## Gates

Before admission reproduce F431's anchor and 4,096 results
including identical filler and names, and check F433 code and
weights. Check target identity, rates, windows, short and long
validation coverage, query causality, updates in all four
settings and exact preservation of the frozen parameters.
Check analytic cost, resampling and thresholds. Stop on a failed
gate, nonfinite training, short validation above four bits,
long validation above six bits after 512 steps, exhausted budget
or failed replay. Replay validation, predictions and exposure
from saved models and independently audit schedules, checkpoint
identities, score arrays and verdicts on CPU.
