# F00127 · Can a rolling loss check detect a gradual change?

**Complete · 28 December 2026** · Source `exp/00127` (`40db1908`) · [Plan](../tasks/00115-gradual-style.md) · [Training](../dev/gradual_style.py) · [Reproduce](Makefile)

**Rolling missed both gradual changes.** Across 16,384
passages in each order it never split. It improved on
Shakespeare, then lost about 0.40 bits per character during
the return to stories. A permanent pair kept the improvement.
With the same texts mixed abruptly, Rolling split within
18 passages and kept the improvement too.

[Inspect the moving threshold, assignments and tests](/home/user/data/research/llm-fundamentals/exp_00127/001_gradual/comparison.html) · [Scores](/home/user/data/research/llm-fundamentals/exp_00127/001_gradual/summary.json)

## Only the spacing changed

Keep the texts and initial states from
[F125 Fresh](../00125-rolling-loss/README.md). Start with
[F111 Most](../00111-one-learner/README.md) after 32,768
GPT-3.5 TinyStories. Earlier practice used Shakespeare then
GPT-4 stories (SG) or the reverse (GS).

After 4,068 stories, mix 6,144 stories and 2,048 Shakespeare
passages, then return to stories for 4,124. Preserve order
within each source. Across eight blocks of 1,024 place 32,
96, 160, 224, 288, 352, 416 and 480 Shakespeare passages at
random positions. For the plain control put each passage's
paired story back in its slot. Neither order alerted on
either stories-only schedule.

Single learns alone. Permanent starts two identical copies.
Rolling starts one learner. After every passage from 288,
Rolling compares the last 32 suffix losses to the preceding
256. An alarm requires a mean above the earlier mean plus
15/16 of its sample standard deviation. The latest snapshot,
taken every 64 passages, then joins from the next prediction.
With two readers, score the last 96 characters with equal
initial weights updated after each character. Give the sole
update to the better reader on all 128 targets, first on ties.
Keep optimizer state and the effective rate of 0.0001. No
labels, boundary hints, replay or test feedback. The closed
exam stayed sealed.

## Why there was no alarm

Numbers count from the start of the mix. The gap is recent
mean minus threshold in bits per character on Single's
uninterrupted path. The last columns show the first alarm
or, for a miss, the closest approach during the mix.

| Order | Mix | Alarm | Peak gap in 128 | Passage | Recent mean | Threshold |
|---|---|---:|---:|---:|---:|---:|
| SG | Fresh | 18 | +0.19656 | 18 | 1.93508 | 1.88257 |
| SG | Gradual | none | −0.09946 | 275 | 1.94197 | 1.98592 |
| GS | Fresh | 17 | +0.23972 | 17 | 1.87420 | 1.85333 |
| GS | Gradual | none | −0.09556 | 275 | 1.93966 | 1.97640 |

Fresh first showed Shakespeare at passage 4 and supplied 31
examples by the 128-passage deadline. The alarms followed
seven and six examples. Both promoted a snapshot from 4,032,
before any Shakespeare in this run. Gradual supplied just three
examples by the deadline, at 22, 32 and 106.

At passage 275, recent loss in Gradual **exceeded the value
that triggered Fresh** in each order. The threshold had risen
further. The reference included four Shakespeare passages
and both its mean and spread had grown. At passage 7,508
even 22 Shakespeare passages in the last 32 fell short. The
preceding 256 already contained 109.

## Learning and loss through the return

Frozen loss on 506 open passages per source. Lower is better.
The first three scores are Shakespeare before and after the
mix and after the return. On Gradual, all of Rolling's
forecasts and updates matched Single's exactly.

| Mix | Order | Rule | Before | Mixed | Final | Final stories |
|---|---|---|---:|---:|---:|---:|
| Gradual | SG | Rolling | 3.18270 | 2.54505 | 2.94344 | 1.61925 |
| Gradual | SG | Permanent | 3.15223 | 2.44151 | 2.44126 | 1.63923 |
| Gradual | GS | Rolling | 3.25291 | 2.56365 | 2.96394 | 1.59395 |
| Gradual | GS | Permanent | 3.23529 | 2.45181 | 2.45512 | 1.61342 |
| Fresh | SG | Rolling | 3.18270 | 2.43810 | 2.43788 | 1.62893 |
| Fresh | GS | Rolling | 3.25291 | 2.44982 | 2.44950 | 1.60279 |

Only the Shakespeare acquisition criterion passed on Gradual.
Stories worsened by 0.04273 and 0.03617 through mixing, over
the 0.03 allowance, then recovered. Live Shakespeare loss
improved from 3.038 to 2.589 and 3.113 to 2.599 over the
first and last 256 examples. Across the mix Rolling trailed
Permanent by 0.152 and 0.142 on Shakespeare and by 0.044 and
0.041 overall.

Permanent gave its first reader 2,038 of 2,048 Shakespeare
updates in both orders, then only nine and 19 updates during
the return. Its first reader alone finished at 2.43131 and
2.44482 on Shakespeare. The pair lost at most 0.00332 through
the return and beat Rolling by 0.502 and 0.509 at the end.

## Cost and limits

Per gradual stream, Rolling paid for 16,097 checks and 256
snapshots. It made Single's 2,097,152 live target forecasts
and 777,216 probe forecasts. Permanent doubled both and
switched the update recipient 5,931 and 6,035 times. Both
Rolling and Permanent reserved 13,492,224 bytes for weights
and moments, twice Single's count. This excludes activations,
logs and checkpoint files. Neither miss earns a saving under
the plan.

One random schedule, two familiar histories, one seed (2701)
and shared tests cannot establish a false alarm rate. The
spacing of both sources changed. A next test could compare
a slower reference against the rolling one, checking for
false alarms on fresh ordinary stories before crediting
earlier detection.

## Reproduction

With the F125 archive, run `make run page verify OUT=/tmp/gradual-a`.
Repeat into a fresh directory with `PRIOR` set to the
reproduced F125 run. Use `make compare OUT=/tmp/gradual-a REPEAT=/tmp/gradual-b`.
The first repeat was interrupted. After a restart from
opening, all eight CPU trajectories matched exactly in
forecasts, decisions, weights, optimizer states, scores
and HTML. All 32 CPU tests passed before and after.
The [self-review](../dev/verify_gradual_style.py) used
separate code to check both schedules, shared histories,
decisions, costs, scores and sampled double precision predictions.
[Chromium](/home/user/data/research/llm-fundamentals/exp_00127/browser.log)
verified 72 checkpoint views and 768 windows at six widths.

[Block scores and thresholds](/home/user/data/research/llm-fundamentals/exp_00127/metrics.log) · [Source checksums](/home/user/data/research/llm-fundamentals/exp_00127/source.sha256) · [116 result files](/home/user/data/research/llm-fundamentals/exp_00127/results.sha256) · [Verification](/home/user/data/research/llm-fundamentals/exp_00127/full.log) · [Repeat](/home/user/data/research/llm-fundamentals/exp_00127/compare.log)
