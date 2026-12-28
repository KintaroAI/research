# F00129 · Can one learner invite only part of a second one?

**Complete · 28 December 2026** · Source `exp/00129` (`52ab1c53`) · [Plan](../tasks/00117-compact-split.md) · [Training](../dev/compact_split.py) · [Reproduce](Makefile)

**Both partial backups passed all six abrupt changes.** The
smaller one, Interface, used **17.6% less storage while waiting
and 29.4% less during training after the split** than a full
backup. Its largest loss penalty was 0.02899 bits per character
on live Shakespeare, close to the 0.03 limit. The cost came
mainly during learning. Interface lost less than 0.00065
on Shakespeare during the return to stories.

[Compare the backups and their roles](/home/user/data/research/llm-fundamentals/exp_00129/001_split/comparison.html) · [Scores, costs and checks](/home/user/data/research/llm-fundamentals/exp_00129/001_split/summary.json)

## What has to survive until the alarm?

Every 64 passages, replace the backup with a snapshot of
selected weights, their Adam moments and step. The whole
learner keeps changing. At the [F125 Rolling](../00125-rolling-loss/README.md)
alarm, freeze the **current** values of all remaining weights,
share them between both paths and discard their optimizer
state. The second path combines those values with private
weights saved 8–54 updates earlier. The first keeps its
current private weights. Neither path is released.

Both [F126](../00126-choose-style/README.md) choices keep the
feedforward layers private. **Interface** adds position
embeddings, tied character weights and final normalization.
**Late** adds attention in the last block instead. Full
Rolling saves and trains a complete second model.

After each passage starting at 288, compare the last 32
suffix losses with the previous 256. Split
when the recent mean exceeds the previous mean by more than
15/16 of the previous sample standard deviation. From the next
passage, give each path equal weight at the start of each
96-character suffix and reweight after each observed character.
Only the path with lower total loss over 128 targets gets
the update, with ties going to the first path. Use AdamW at
effective rate 0.0001 and clip at 1. No source labels, timing
cues, prior assignments, replay or test feedback.

## Where the smaller pair paid more

Use F125's two earlier training orders, Shakespeare first
(SG) and GPT stories first (GS), seed 2701. Interleave
2,048 Shakespeare passages with 6,144 stories after 4,052
stories in Early or 4,084 in Late. Fresh permutes the same
mix after 4,068 stories. Return to stories until passage
16,384. Alarms matched Rolling exactly, 17–23 passages
after mixing began. The four stories-only controls from
F125 stayed silent.

Both backups passed all six F125 checks in every case.
Require an alarm within 128 passages and none on the control,
a gain on Shakespeare of at least 0.03 bits per character,
retention through return, stable stories and comparisons
against Single and Permanent. Use 0.03 as the tolerance for
loss increases and require a final Shakespeare advantage of
at least 0.03 over Single.

Worst is the largest excess over full Rolling in bits per
character across eight additional comparisons. These cover
live stories and Shakespeare during mixing, the whole mix,
the return, and both styles tested at the end of mixing
and after return.
The remaining columns show Interface on 506 held passages
per style. Change measures Shakespeare loss during return.
Lower is better.

| Order | Mix | Delay | Interface worst | Late worst | Shakespeare at mix end | Change | Final story |
|---|---|---:|---:|---:|---:|---:|---:|
| SG | Early | 23 | 0.02419 | 0.01956 | 2.44738 | −0.00025 | 1.62666 |
| SG | Late | 20 | 0.02304 | 0.02028 | 2.44697 | −0.00011 | 1.62951 |
| SG | Fresh | 18 | 0.02444 | 0.02002 | 2.44660 | −0.00015 | 1.62627 |
| GS | Early | 20 | 0.02757 | 0.02666 | 2.46659 | +0.00064 | 1.59569 |
| GS | Late | 20 | 0.02817 | 0.02664 | 2.46713 | +0.00052 | 1.59841 |
| GS | Fresh | 17 | 0.02899 | 0.02815 | 2.46891 | −0.00014 | 1.59668 |

Live Shakespeare was the hardest comparison for Interface
in all six cases. On the first 256 Shakespeare passages it
cost 2.882–2.968, **0.037–0.054 worse** than Rolling. On the
last 256 it cost 2.452–2.504, only 0.009–0.022 worse.
The limit applied to all 2,048 together. Late started at
2.856–2.941 and ended at 2.456–2.508. It had the smaller
worst gap in every case. Both cleared the 15% storage
requirement, so the plan favors the smaller Interface.

Interface improved on held Shakespeare by 0.726–0.784
during mixing. Single lost 0.286–0.325 during return.
Interface finished 0.495–0.504 better than Single on
Shakespeare and 0.002–0.008 worse on stories. Its largest
penalty against a pair active from the beginning, Permanent,
was 0.02351 across live and final comparisons. On returning
stories it beat Rolling by 0.0065–0.0073.

## Which path took Shakespeare?

In five cases the Interface backup received at most five
Shakespeare updates. In **GS Fresh** it received **2,036 of
2,048**, against **12** for Rolling's backup. Late gave its
backup 2,029. During the 4,124 returning stories the Interface
backup took just 10 updates and Rolling's took 4,117.

The individual forecasts confirm the reversal. On final
Shakespeare the Interface backup beat its first path 2.459
to 3.276. Rolling's first path beat its backup 2.439 to 3.286.
Of 12,299 assignments after the alarm, 12,116 went to different
path indices. Swapping the names leaves 183 disagreements.
Across the six runs Interface changed which path learned
3,125–3,213 times.

## What did sharing save?

| Rule | Private weights per path | Watching, bytes | Training after split, bytes | Inference weights |
|---|---:|---:|---:|---:|
| Rolling | 562,176 | 13,492,224 | 13,492,224 | 1,124,352 |
| Interface | 364,032 | 11,114,496 | 9,529,344 | 926,208 |
| Late | 380,160 | 11,308,032 | 9,851,904 | 942,336 |

Count resident 32-bit weights and two optimizer moments per
trainable weight. Inference counts distinct weights alone.
Interface saved 17.6% at inference. This excludes scalar
clocks, activations, gradients, temporary copies and tests.
Each split still required two forecasts per passage from
activation onward. All three rules predicted 3,668,992–3,673,088
live targets versus 4,194,304 for Permanent and 2,097,152 for
Single. These counts do not establish a wall-time saving.

These are related trajectories from one seed, two familiar
styles and a reused mix. The experiment inherits Rolling's
dependence on a detectable arrival. Test Interface on an
independent initialization encountering unfamiliar text,
keeping full Rolling as the paired control.

## Verification

With F125 available, run `make run page verify OUT=/tmp/split-a`.
Repeat in a fresh directory with `PRIOR` set to the independent
F125 repeat, then run
`make compare OUT=/tmp/split-a REPEAT=/tmp/split-b`.
All 13 tests passed before and after. [Independent checks](../dev/verify_compact_split.py)
verified the common history through the alarm, inherited
weights, moments and clocks, shared storage, frozen values,
sampled double precision forecasts, assignments, scores,
costs and decisions. All 12 trajectories reproduced exact
arrays, logical states, scores and HTML. Offline Chromium
checked 72 views at each of six widths. The closed exam
stayed sealed.

[Source hashes](/home/user/data/research/llm-fundamentals/exp_00129/source.sha256) · [194 results](/home/user/data/research/llm-fundamentals/exp_00129/results.sha256) · [Audit](/home/user/data/research/llm-fundamentals/exp_00129/full.log) · [Repeat](/home/user/data/research/llm-fundamentals/exp_00129/compare.log)
