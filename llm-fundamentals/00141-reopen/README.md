# F00141 · Can uncertainty reopen competition?

**Complete · 28 December 2026** · Source `exp/00141` (`d4e08055`) · [Plan](../tasks/00129-reopen.md) · [Run](../dev/reopen.py) · [Reproduce](Makefile)

**Reopening helped when the text changed halfway through a
passage. It also interrupted a specialist that was already
right.** When a story turned into Shakespeare, monitoring
recent error brought in the Shakespeare reader on all 96
joined passages, including cases where both were already active.
F140's two checks missed 75. Going back
to stories was harder. Monitoring still missed 23 of 96.

On natural passages, keep **Second** from F140. It alone
met every quality and cost target. Continuous error monitoring
had slightly lower average loss across the mixed stream but
missed the first-return limit by 0.00066 bits per character
on seed 2703. Adding predictive entropy widened the miss.
The two continuous rules shared the same calibration alert
rate. Actual calls differed.

[Explore the four timelines](/home/user/data/research/llm-fundamentals/exp_00141/001_reopen/comparison.html) · [Scores](/home/user/data/research/llm-fundamentals/exp_00141/001_reopen/summary.json) · [Error breakdown](/home/user/data/research/llm-fundamentals/exp_00141/details.log)

## A change inside the passage

[Episode 08](/home/user/data/research/llm-fundamentals/exp_00141/001_reopen/comparison.html?e=08&k=3&m=2&t=81#cases)
shows a complete reversal. Error activated both readers on
target 37. The Shakespeare reader took over at 39. The input
switched to a story at 65. Error reopened competition at 81
and the story reader took over at 84. Second stayed with the
Shakespeare reader. On the last 64 predictions, Error cost
2.16801 versus 2.63300 for Second.

For this diagnostic only, join the opening 64 targets of the
first play to the last 64 of the story it displaced, and vice
versa. Use the same pre-update weights. No training on joins,
no event signal and no contribution to the main scores.
The incoming specialist won the second half on 96/96 switches
to Shakespeare and 95/96 to stories when tested alone.

Loss covers targets 65–128. Wait counts targets until first
use of the incoming reader, including use in a mixture.
Immediate use costs zero wait and failure counts as 64.
Reopened counts passages with a subsequent invitation after
release during the second half.

| Switch and rule | Loss | Mean wait | Never active | Never solo | Reopened |
|---|---:|---:|---:|---:|---:|
| To Shakespeare · Always | 2.87624 | 0.00 | 0 | 96 | 0 |
| To Shakespeare · Second | 3.25550 | 50.00 | 75 | 90 | 0 |
| To Shakespeare · Error | 2.79971 | 10.17 | 0 | 50 | 24 |
| To Shakespeare · Confidence | 2.82839 | 13.38 | 0 | 36 | 24 |
| To stories · Always | 2.19002 | 0.00 | 0 | 96 | 0 |
| To stories · Second | 2.33919 | 56.00 | 84 | 95 | 0 |
| To stories · Error | 2.05684 | 19.40 | 23 | 86 | 53 |
| To stories · Confidence | 2.05929 | 19.53 | 22 | 83 | 53 |

The clearest test of reopening is when the outgoing reader
was alone at 64 after both had run. In the Shakespeare-to-story
direction, Error brought the other reader back on **48/71**
such passages. Only **8/71** ended with the story reader
alone. In the opposite direction, Error reopened on all six
eligible passages. Much of its forward gain involved calling
a specialist for the first time. The subsets depend on the
policy. The full 96 per direction give the paired comparison.

Always carries the earlier evidence across the join. Restarting
a mixture on fresh evidence can help there. A synthetic join
can itself be surprising, and these passages often used almost
the full budget. Error averaged 245.94 forecasts on switches
to Shakespeare and 229.68 on switches to stories, out of 256.

## How the comparison works

Use the same twelve final [F135](../00135-live-arrivals/README.md)
pairs as [F140](../00140-second-chance/README.md), trained through
4,124 stories. The reader with more wins in the last 1,024 updates
is the busy reader. The other is the quiet reader. Restore their
separate weights, Adam moments and clocks for eight draws per pair.

Each draw starts two 320-passage streams with 64 identical
stories. One continues with stories. In the other, Shakespeare
replaces one story at random in each of the remaining eight
blocks of 32. The [fresh sample](../dev/reopen_text.py) includes
30,720 TinyStories GPT-3.5 excerpts from shard 18 and 768
Gutenberg Shakespeare excerpts. Exclude shared 48-byte spans
within this sample, earlier training and open probes, and both
lanes of F139 and F140. The closed exam stayed sealed.

Predict characters 33–128 from the actual preceding text. Score
before learning in bits per character. Lower is better. All rules
share the same learning history. After each passage both readers
supply training losses on all 128 targets. Only the lower-loss
reader gets an AdamW step at 0.0001 with gradient norm clip one.
Ties go to reader zero. No replay, source labels or switch signals.

- **Always** mixes both readers throughout the scored continuation.
- **Second** keeps F140’s historical loss checks after 32 and
  64 characters. An invitation can happen only once per passage.
- **Error** checks the active reader’s mean loss on the previous
  32 characters before each eligible prediction.
- **Confidence** checks both recent loss and the active reader’s
  uncertainty. Use mean Shannon entropy of the last 16 distributions
  over all 256 outputs, including the current forecast. This can
  trigger help before the outcome is known.

For each reader, standardize the two signals over 64 × 96 windows
in the opening stories. For Error take the loss score. For Confidence
take the larger of the two scores. Freeze each rule’s cutoff halfway
between the 18th and 19th highest passage maxima, giving 18/64
calibration alerts. This sets the same initial alert frequency on
calibration only. In all 96 draws, Confidence raised the busy
reader’s error threshold. The median increase was 0.425 standard
deviations. Both readers calibrate on stories. This could make
the return to a story hard to detect for the Shakespeare reader.

The [online router](../dev/reopen.py) starts each passage with
the busy reader. At an alert, the other reader catches up from
its retained state. Start mixing with equal shares. Update
each share according to the probability that reader assigned
to each observed character. As in [F116](../00116-prefix-agreement/README.md),
let one reader continue alone only when it won the 32 characters
before the call and gained an eight-bit advantage since the call. Charge both on the crossing character. The continuous
rules allow another alert after 16 solo predictions to limit
repeated calls on the same evidence.

A **reopening** is another call after a release. A **handoff**
means a different reader actually predicts alone. Both can
be active for the rest of a passage without a handoff.

## First use on unmodified passages

| Pooled sample | Always | Second | Error | Confidence |
|---|---:|---:|---:|---:|
| First return | 2.52180 | 2.53459 | 2.54594 | 2.55415 |
| Later returns | 2.53058 | 2.53701 | 2.54597 | 2.55388 |
| Mixed stories | 1.69984 | 1.69382 | 1.69297 | 1.69282 |
| Plain stories | 1.70004 | 1.69400 | 1.69322 | 1.69311 |
| Mixed overall | 1.72576 | 1.72016 | 1.71963 | 1.71973 |

On these 96 first continuations the quiet reader beat its
partner every time. Every rule eventually used it. It won
767/768 Shakespeare continuations overall.
[Scoring](../dev/reopen_score.py) separates availability from
the loss paid while deciding.

- **Calls came later.** Second called after 32 characters on
  91 first returns. Error did so on 78 and Confidence on 72.
  In [episode 89](/home/user/data/research/llm-fundamentals/exp_00141/001_reopen/comparison.html?e=89&k=0&m=2&t=40#cases),
  both continuous rules caught a miss after 39 characters,
  25 sooner than Second.
- **Entropy gave useful warnings at a cost.** On four first
  returns Confidence called earlier than Error. All four
  improved, saving 31.32 bits together. It called later on
  19 and lost on all 19, costing 125.78 bits. This compares
  two calibrated policies. It leaves open what adding entropy
  at an unchanged error threshold would do.
- **A new call gave both readers equal weight again.**
  [Episode 05](/home/user/data/research/llm-fundamentals/exp_00141/001_reopen/comparison.html?e=05&k=0&m=3&t=122#cases)
  shows two reopenings after the quiet reader won. Across
  first returns, Error reopened **103 times on 62 passages**
  and Confidence **81 times on 57**. Every reopening followed
  a quiet-reader win. None produced a new solo winner. In
  [the breakdown](../dev/reopen_detail.py), rejoined intervals
  account for +0.01010 of Error's +0.02414 pooled excess over
  Always. This attribution by time leaves the effect of
  changing the initial shares open.

Test each of the first four rows per seed against a +0.03
limit. Each seed represents six related pairs, 48 first
returns, 336 later returns, 11,904 other stories and 12,288
plain stories. Mixed overall is descriptive. The busy reader
alone cost +0.71644 and +0.70152 on first returns, clearing
the challenge check.

| Seed and sample | Always | Second Δ | Error Δ | Confidence Δ |
|---|---:|---:|---:|---:|
| 2702 First return | 2.56513 | +0.00322 | +0.01763 | +0.02950 |
| 2702 Later returns | 2.54469 | +0.00693 | +0.01465 | +0.02253 |
| 2702 Mixed stories | 1.70958 | −0.00611 | −0.00677 | −0.00707 |
| 2702 Plain stories | 1.70982 | −0.00621 | −0.00687 | −0.00685 |
| 2702 Mixed overall | 1.73576 | −0.00571 | −0.00609 | −0.00611 |
| 2703 First return | 2.47847 | +0.02237 | +0.03066 | +0.03520 |
| 2703 Later returns | 2.51647 | +0.00594 | +0.01613 | +0.02407 |
| 2703 Mixed stories | 1.69009 | −0.00594 | −0.00697 | −0.00697 |
| 2703 Plain stories | 1.69027 | −0.00588 | −0.00678 | −0.00702 |
| 2703 Mixed overall | 1.71577 | −0.00550 | −0.00619 | −0.00596 |

Omitting each pair in turn moves Error’s first excess on
2703 between +0.02582 and +0.03472. Its failure is close.
For the 23,808 unchanged story positions, mixed minus plain
loss was within 0.00012 of zero for the four rules.

## Work and timing

| Rule on mixed text | Invited | Reopened | Extra calls | Handoffs | Forecasts saved |
|---|---:|---:|---:|---:|---:|
| Second | 7630 | 0 | 0 | 883 | 40.60% |
| Error | 7574 | 1110 | 1426 | 1000 | 37.35% |
| Confidence | 7435 | 1012 | 1244 | 950 | 37.84% |

Invited and reopened count passages among the 24,576 mixed
positions after calibration. Extra calls and handoffs count
events. Of 8,679 Confidence calls, 3,904 came from entropy
alone, including 3,765 on ordinary stories. Charge every missing forecast through the last joint
target, even when supplied in a batch during catch-up. Each
rule cleared 35% work savings in both streams on both seeds.

Milliseconds per passage on the AMD EPYC 7702P with 32 pinned
single-thread workers. Each worker evaluated the two readers
sequentially when both were active. Measure cached execution
including alerts and catch-up over four rotating rounds at
one random position per block. Measure first returns and
matching stories separately.

| Sample | Always | Second | Error | Confidence |
|---|---:|---:|---:|---:|
| Mixed · 1 | 194.32 | 97.68 | 104.75 | 105.47 |
| Plain · 1 | 195.53 | 97.33 | 103.80 | 104.63 |
| First return · 1 | 194.55 | 106.57 | 148.16 | 148.31 |
| Paired story · 1 | 195.07 | 98.03 | 103.88 | 105.57 |
| Mixed · 2 | 196.54 | 98.58 | 105.78 | 106.35 |
| Plain · 2 | 197.97 | 98.65 | 105.17 | 105.87 |
| First return · 2 | 196.29 | 107.73 | 149.40 | 149.53 |
| Paired story · 2 | 197.31 | 99.13 | 105.11 | 106.70 |

Error saved 46.10% and 46.18% of mixed prediction time, compared
with 49.73% and 49.84% for Second. All three cleared 10% elapsed
savings in both streams on both runs. Each run also paid for
61,440 shared training steps, 25.79 and 25.94 ms per step including
entropy recording. Calibration and training still ran both
readers. Weights and Adam moments still need 13,492,224 bytes
plus caches, clocks and other state.

## Decision

Keep Second as the reference for rare returns at passage
boundaries. Neither continuous rule passed the required
per-seed loss check. The additional preference tests for
improvement and comparable work cannot promote either rule.

Keep Error for investigating changes within a passage.
Next, change only the starting shares on a **reopening**.
Try 90% for the incumbent and 10% for its returning partner,
keeping the first invitation equal and the release evidence
unchanged. Compare first-return loss and recovery in both
directions on identical routes. Reject it if protecting the
current winner erases the gain on transitions.

## Checks and reproduction

The [plan](../tasks/00129-reopen.md) at `e6091a12` preceded
implementation. Training and dispatch used `7d193aa6`.
An interrupted attempt ended after 89 episodes. We excluded
it and restarted from the same F135 checkpoints. Both reported
runs used the same fresh draws. A repeat checks reproducibility
and adds no independent seeds.

Use the archived F101, F128, F133, F135, F139 and F140 inputs.
From this directory, choose fresh output paths and run

```sh
make run score verify details page OUT=/tmp/reopen-a
make run score verify details page OUT=/tmp/reopen-b
make compare OUT=/tmp/reopen-a REPEAT=/tmp/reopen-b
```

The [independent audit](../dev/verify_reopen.py) checked source
exclusions, recalculated losses and entropy at the openings in
double precision, and reconstructed alerts, mixture losses,
costs, switches and splices from the pre-update traces. It checked
61,440 update recipients and 24 saved endpoints per run.
All 6,912 sampled cached continuations matched routing decisions.
The largest loss discrepancy was 0.00006151 nats per target
within the 0.0003 tolerance. The [repeat](/home/user/data/research/llm-fundamentals/exp_00141/compare.log)
matched deterministic outputs. All 26 Python tests and the
shared CUDA suites passed.

[Audit](/home/user/data/research/llm-fundamentals/exp_00141/full.log) · [Repeat audit](/home/user/data/research/llm-fundamentals/exp_00141/repeat-verified.log) · [Browser tests](/home/user/data/research/llm-fundamentals/exp_00141/browser.log) · [Source hashes](/home/user/data/research/llm-fundamentals/exp_00141/source.sha256) · [Result hashes](/home/user/data/research/llm-fundamentals/exp_00141/results.sha256)
