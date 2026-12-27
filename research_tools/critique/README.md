# Does an independent critic improve an experiment?

**27 December 2026 · Retrospective pilot.** Start with the full plan and ask a single editor
for one check that could change the conclusion. A separate critic did not earn a permanent
place in the workflow. The solo editor won six of eight comparisons and proposed the only
check that revealed a new distinction in the historical data. No original pass or fail changed.

[Protocol](PLAN.md) · [Votes](VOTES.md) · [Measurements](MEASUREMENTS.json) · [Reproduce](REPRODUCE.md)

## What changed since the first pilot

[The previous test](../reasoning/README.md) found that summaries could lose important controls.
Here we retained eight full plans committed before their outcomes, two from each topic and
none from that test. Each plan remained binding. Fresh sessions prepared three short alternatives
for how to interpret the experiment.

- **Original** restated the intended scientific decision.
- **Solo** asked one editor for a single additional check using the planned observations.
- **Assisted** gave a different editor the same task plus an independent critic's concern.

Both editors had 50–75 words. All original safeguards and budgets stayed in place. The
assisted option cost an extra reading of each plan. The historical plan supplied the research
design. Holding it fixed isolates the editing step and leaves toolbox discovery untested.

Three fresh reviewers per case ranked the instructions alongside the complete plan without
outcomes or authorship labels. Each alternative appeared once in each position. Two strict
votes were needed to win. All three reviewers agreed on seven cases. The eighth split 2–1.
Both edits beat the original in all eight. No reviewer flagged a material breach.
The assisted editor won **2/8** against solo, below the planned six wins, and lost **6/8**,
above the allowance of one. It also produced no confirmed change of interpretation.

## Did a preferred edit actually improve the answer?

After freezing the votes we applied **all 16 checks** to archived open measurements, without
new model predictions or learning. We compared them with the original reports. As an extra
check after seeing the results, two fresh readers reviewed the measurements and the reports
without the initial votes or editor identities. They agreed on all 16 classifications.
See [reading 1](read1.json), [reading 2](read2.json) and the [label assignment](interpret.py).

| New information beyond the report | Solo | Assisted | Total |
|---|---:|---:|---:|
| Reversed a scientific decision | 0 | 0 | 0 |
| Qualified the interpretation | 1 | 0 | 1 |
| Confirmed an explanation with additional evidence | 3 | 4 | 7 |
| Already reported or directly tabulated | 4 | 2 | 6 |
| Inconclusive or no eligible comparison | 0 | 2 | 2 |

Both editors added useful checks. Reviewers' preference for an amendment substantially
overstated how often it would change what we learned. They saw the original plans but could
not know what the final reports had already analyzed.

## The new finding from [V482](../../visual-motor-agent/00482-vision-drift/README.md)

A frozen Transformer predicted letters and moving Discs. After 20,000 updates to the encoder
and decoder on cursor boards, both forecasts and reconstructions of the correct future had
deteriorated. The original report counted the two types of failures separately. The solo editor
asked whether forecasts also vanished on **the exact targets that both vision pairs could
still reconstruct**.

| Target | All targets | Reconstructed by both | Forecast hits lost there | Hits gained there | Net loss across all targets |
|---|---:|---:|---:|---:|---:|
| Food centers at +8 | 2,048 | 1,086 | 618 | 3 | **30.03 points** |
| Letters at +7 | 14,336 | 71 | 71 | 0 | 0.50 points |

The proposed comparison kept the original denominator. The 615 net food losses on readable
targets alone exceeded the ten-point threshold. The published totals could not establish
this. With 1,143 forecast losses, 962 reconstruction losses and seven forecast gains, the
overlap could have left as few as 174 net losses on readable targets, just 8.50 points.

This narrows the explanation for the food failure. Losing the ability to locate objects
in the correct future cannot account for the entire forecast loss. The test cannot establish
whether the past motion cues or the predicted codes survived. For letters even the maximum
possible loss on 71 jointly readable targets falls below ten points. The letter check had
too little room to distinguish explanations.

The assisted comparison asked how often recognition failed among lost versus retained
forecasts that started correct on both measures. Just **two** baseline forecasts in each
world remained correct in this subset. Both lost recognition. That comparison was inconclusive.
Neither world passed the original requirement of at most two points of aggregate recognition
loss. An independent target-by-target recount verified both checks.

## What the remaining checks showed

| Case | Solo | Assisted |
|---|---|---|
| [F89](../../llm-fundamentals/00089-parent-returns/README.md) | Updating the returning story parent lowered its own loss by 0.02349–0.02984 bits per character across three starts. | Each had 1,023 matched excerpts after the first skipped update. The absent Shakespeare parent had 960 but only two skips. Two of three primary starts still passed. |
| [C26](../../column/00026-short-duels/README.md) | In seven matched starts the old shortcut survived 5–215 updates past stable recovery. | All seven had matching starting pairs and earlier use of the correct cue. The report already showed both contrasts. Two deadlines still failed. |
| [S32](../../thalamus-sorter/00032-refuse-links/README.md) | Hidden shared-drive AND accepted every pair, losing 12.63 and 12.42 points against fallback. Sparse hidden AND accepted none. | All 188 accepted visible pairs were correct. Both facts were in the report. |
| [S34](../../thalamus-sorter/00034-cue-motion/README.md) | Requiring both arrangements to pass, the learned match alone won 344 of 384 placements at 60° and 16 at 120°. The fixed match never won alone. | A geometric bound explained all 3,072 narrow misses. None of three misses at 60° met that sufficient bound. |
| [V484](../../visual-motor-agent/00484-visual-choice/README.md) | Group frequencies reproduced the labeled control exactly. Each world always chose the same vision pair. | No old-world history chose the alternate pair. A comparison of confidence on gains and losses was impossible. |
| [F93](../../llm-fundamentals/00093-accumulated-error/README.md) | Both i↔o continuations supplied enough fresh evidence within 16 readings. One first alarm had already fired 2,039 excerpts early. | All four timely first alarms started the continuation with a zero counter. No carried balance was needed. Nine controls still failed. |
| [C30](../../column/00030-first-conflict/README.md) | All seven extra late errors occurred on clean visible starts, as previously reported. | The first protection affecting selection spared a spurious pair in all eight shortcut cases. Shift probes scored the deployed shortcut. Standalone accuracy of the alternative was unavailable. |

The strongest assisted check was S34. The predictor averages two positions. Multiply the
weight on the other disc by the distance between the two direct forecasts. If that displacement
exceeds one pixel plus the direct forecast error, even a favorable error direction cannot
save the hit. This confirmed the report's explanation on every narrow-angle request even
though the correct disc always received the larger weight.

[Language code](language.py) · [Columns](columns.py) · [Sorting](sorting.py) · [Vision](vision.py)

## Limits and next step

Eight deliberately selected cases and two author batches cannot establish a general ranking.
All writers and readers came from the same model family. They worked in fresh contexts on
a shared filesystem with instructions to use only their packet. A reviewer could recognize
the original by its emphasis on existing safeguards. These tests allowed only analysis of
already specified measurements. A critic might be more valuable before data collection
when a missing control can still be added. That remains untested.

For the next temporary branching study, ask one editor to state which matched observation
could change the interpretation, whether enough eligible cases could exist, and which
measurements must be logged before testing. Compare the parent's own losses and the routed
loss with and without it on the **same examples**, before any return practice. Preserve all
primary controls. Record whether the prospective check affected a decision before considering
a change to the default skills.
