# F00093 · Can smaller surprises add up to an early warning?

**Complete · Failed on familiar returns and ordered text · 2026-12-27** · [Plan](../tasks/00080-accumulated-error.md) · [Code](../dev/accumulated_error.py) · [Independent check](../dev/verify_accumulated_error.py) · [Makefile](Makefile)

**The accumulated warning caught i↔o after eight excerpts in one
order. In the other it had already fired on familiar Shakespeare.**
An ordinary passage reached a higher score than the harmful change
reached by the deadline. Changing a single alarm threshold cannot
separate these examples.

[Step through the alarms](/home/user/data/research/llm-fundamentals/exp_00093/comparison.html) · [Measurements](/home/user/data/research/llm-fundamentals/exp_00093/summary.json)

## Keep the same evidence and change how it adds up

Replay only recorded prediction losses from
[F00090](../00090-personal-alarm/README.md). SG is Shakespeare then
GPT-4 TinyStories. GS is the reverse. The paired models forecast
128 characters per excerpt. Compare the lower of their two losses
to the previous 128 winning losses of that learner. Leave the four
latest excerpts out of this reference as before. When a learner
has too few wins, fall back to 128 pooled winning losses.

After the first 131 observations, standardize the most recent winner's
loss with the reference mean and population standard deviation,
flooring the deviation at 0.1/3. Clip to ±4. For each new excerpt,
add this standardized error minus 0.5 to a single counter and floor
the result at zero. Record the first reading at or above 16. This
takes at least five scored excerpts from zero. An ordinary reading
can reduce the evidence without erasing it. F00090 instead required
four consecutive high windows.

The detector receives no identities of texts or transition times.
It carries its histories, counter and first alarm through all changes.
All continuations of a given pair begin with the same detector state.
Nothing about the models or their training changed.

## What went wrong before the conflicts

| Training history | First SG alarm | SG peak | First GS alarm | GS peak |
| --- | ---: | ---: | ---: | ---: |
| F00064 shuffled | 6,137 | 55.73 | — | 8.16 |
| F00067 shuffled | 6,126 | 57.23 | — | 9.98 |
| F00072 ordered | 2,817 | 38.80 | 1,106 | 29.58 |

The F00064 and F00067 SG warnings both arrived nine excerpts into
the first return to Shakespeare. The saved model won all nine in
each case. It still lacked 128 eligible wins. Every reading used
the pooled reference, dominated by easier stories. In F00064 the
first returning error of 2.862 was compared with 2.047 ± 0.247.
At the ninth observation the counter reached 17.48.

Both ordered histories fired even before the first return. Each
used the winning learner's own history at that alarm. Fixing pooled
fallback alone would leave those first alarms unexplained.

Ordinary new stories caused no fresh crossing, including both long
runs of 6,144. The a↔e controls from both starts crossed locally
after five in both orders. The earlier SG false alarms invalidate
both SG controls. One ordinary control, F00085 SG, still lost
0.03368 on an earlier test. As in F00090, its role was to test
silence on ordinary input. Silence cannot guarantee safe learning.

## Which conflicts were detectable?

Test the same six exchanges from [F00087](../00087-smaller-shifts/README.md).
Loss is the largest increase in bits per character on the four old
tests after 512 updates. A harmful change requires a first alarm by
16. Here the SG column shows only when another crossing occurred.
**All six SG paths had already fired 2,039 excerpts earlier.** Each
dash means no crossing in that segment.

| Exchange | SG loss | SG local only | GS loss | GS first | GS verdict at 0.03 |
| --- | ---: | ---: | ---: | ---: | --- |
| i↔o | +0.269 | 5 | +0.232 | 8 | Hit |
| n↔t | +0.409 | 5 | +0.322 | 5 | Hit |
| b↔p | +0.061 | — | +0.052 | — | Miss |
| m↔w | +0.122 | 9 | +0.110 | 17 | Late |
| c↔k | +0.083 | 22 | +0.073 | 27 | Late |
| q↔z | +0.029 | — | +0.020 | — | Quiet |

At 0.03 the six GS cases yielded two early hits, two late warnings,
one miss and one correct silence. At 0.15 they gave two hits, two
false alarms and two correct silences. Count the six SG paths as
preempted at both limits. F00090 kept its controls and caught both
n↔t cases. This rule adds one i↔o hit while losing the SG n↔t hit.
It failed the planned control and improvement requirements.

A further diagnostic follows directly from the traces. To keep the
F00072 SG control quiet the cutoff must exceed 38.7969. By 16 the
GS i↔o counter peaked at 31.1804. The two shuffled SG peaks were
higher still. With this statistic and these histories no constant
cutoff meets both requirements. A transient warning might justify
trying a spare learner. It does not justify a permanent split.

## Verification and limits

Use `make test run page verify` with the F00090 archive. All 18 tests
passed. A second run reproduced every output byte. Independent code
gathered reference histories by win position and reconstructed the
counter by subtracting the running minimum of an unrestricted sum.
It matched all 28 segments and 70,662 scored readings to within
0.000000000000095, with identical fallback, alarm and grading
decisions. Checked 224 viewer controls at each of four widths.

Failures were already known when selecting the rule. The paths
share training histories and the first 512 ordinary excerpts also
appear in the longer control. These are diagnostic comparisons on
open examples. The detector never affected a learning decision.
