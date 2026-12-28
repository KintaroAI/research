# F00119 · Can improving on new text tell a learner when to split?

**Complete · 28 December 2026** · Source `exp/00119` (`ca729a91`) · [Plan](../tasks/00107-own-progress.md) · [Training](../dev/own_progress.py) · [Reproduce](Makefile)

**The alarm worked in eight of eight changes. The pair
passed four of eight.** After word reversal both learners
kept their skills within the agreed margins. After exchanging
r and s they kept the changed spelling, but ordinary stories
on return cost an extra 0.03260–0.04148 bits per character
on the final test. The allowance was 0.03. The harder change
gave the better result against its control.

[Explore all eight cases](/home/user/data/research/llm-fundamentals/exp_00119/001_progress/comparison.html) · [Scores](/home/user/data/research/llm-fundamentals/exp_00119/001_progress/summary.json) · [Per-case differences](/home/user/data/research/llm-fundamentals/exp_00119/metrics.log)

## Predict and learn with one backup

Start from [F111 Most](../00111-one-learner/README.md) after
32,768 ordinary GPT-3.5 TinyStories passages. Earlier training
used Shakespeare then GPT-4 stories (SG) or the reverse (GS),
seed 2701. Keep optimizer state. Run the next 32,768 passages
without replay. After 276 (Early) or 308 (Late), change
16,384, then restore the ordinary spelling. Exchange r and
s, or reverse letters within each complete word of the
normalized story before taking the excerpt. Both changes
are unfamiliar. Use the real past characters.

Every 64 passages copy the moving learner, including moments
and clock. Measure both on the second half of the block.
If practice beats the snapshot on the last 32 suffixes by
more than 0.03 bits per character, keep that snapshot after
the block. This uses no earlier bank of readers. The choice
can first affect the following prediction. Both uninterrupted
ordinary [F113](../00113-protect-return/README.md) controls
stayed quiet over all 32,768 passages.

- **None** trains and predicts alone.
- **Store** retains the opening predictor throughout.
- **Always** keeps the snapshot selected by the alarm and
  continues giving every update to the moving learner.
- **Winner** uses that same alarm. After each passage, award
  the only AdamW update to whichever predictor had lower
  total loss on all 128 targets. The moving learner wins ties.

When two are present, give them equal starting shares for the
last 96 characters. Reweight after each observed character.
Scores include the cost of starting over on each passage.
No source labels, timing hints or test feedback.

## What the pair kept

Lower is better. Delay is measured from the spelling change.
Saved counts changed updates already in the backup when
it was taken. New loss compares the changed probe at the
end against the same test just before return. Final and Live
give the extra loss on ordinary stories relative to Always
on the final test and across the entire return.

| Change | Order | Start | Delay | Saved | New loss | Final | Live |
|---|---|---|---:|---:|---:|---:|---:|
| rs | SG | Early | 44 | 0 | +0.00011 | +0.04148 | +0.03978 |
| rs | SG | Late | 76 | 12 | +0.00035 | +0.04115 | +0.03911 |
| Reverse | SG | Early | 44 | 0 | +0.00000 | +0.00240 | -0.00033 |
| Reverse | SG | Late | 12 | 0 | +0.00000 | +0.00290 | -0.00001 |
| rs | GS | Early | 44 | 0 | +0.00006 | +0.03348 | +0.03499 |
| rs | GS | Late | 76 | 12 | -0.00011 | +0.03260 | +0.03486 |
| Reverse | GS | Early | 44 | 0 | +0.00000 | +0.00400 | -0.00114 |
| Reverse | GS | Late | 12 | 0 | +0.00000 | +0.00284 | -0.00117 |

**Specialization was nearly complete.** The saved learner
won at most one of 16,384 changed passages per run. It took
every update in both the first and last 64 of the return
and all but zero to three of the 16,076 or 16,108 returning
passages. All cases passed the first 64 comparison to Store,
with a worst extra loss of 0.00703.

Without a backup, ordinary loss rose 0.846–0.912 after r/s
and 3.355–3.719 after reversal. With Winner the largest
increase by the middle test was 0.01207. Relative to Always
the changed spelling was 0.893–0.967 better after the r/s
return and 3.966–4.150 better after reversal. Both protection
and assignment mattered on all eight cases.

**Why did the easier task miss?** Compare SG Early. In the
two experiments Winner's saved reader finished ordinary
text at 1.61632 in both. The moving reader trained throughout
by Always finished at 1.57955 after r/s but only 1.62505
after reversal. The comparison is tougher when the moving
reader can make more use of changed practice. That difference
is consistent with transfer. It does not tell us whether
sharing an update would improve the pair.

## Older skills and price

The two current learners did poorly on some much older skills.
At the worst middle or final probe per run the extra loss
against the best invited original was 1.73–1.81. A separate
readout added one invited frozen predictor from four candidates
using the observed prefix. All six older tests then stayed
within 0.01651 of that predictor. Equal initial shares bound
this cost by log₂(3)/96. This guarantee comes from keeping the
original available. The alarm and the primary scores never
use these predictions.

Each case costs 32,768 updates. None forecasts 4,194,304
live targets and Store 8,388,608. Winner and Always forecast
8,364,032 or 8,368,128, including 24,576 or 20,480 temporary
targets respectively. Five or six snapshots, only one held
at a time. Winner uses 13,492,224 bytes for two sets of
weights and moments. The optional frozen bank adds 8,994,816
weight bytes and 5,809,984–5,920,320 target forecasts.
Offline measurements archived another 5,943,808 probe targets
per case across the comparisons.

## Verification and scope

The [plan](../tasks/00107-own-progress.md) `a19a112e`
preceded training. An overlap check found 11 shared 48-byte
fragments after reversing whole words. Before forecasts we
excluded the six affected test excerpts in every rendering.
Use 506 matched ordinary and changed passages plus the 2,560
older ones. No closed exam. Two offsets largely share text
and both prior orders share an initialization. The controls
cover abrupt switches only. [F123](../00123-notice-style/README.md)
later missed all four mixtures with this progress signal.

Use the archived F102, F109, F111 and F113 inputs. Run
`make -j2 run OUT=/tmp/progress-a` on both GPUs, then
`make score verify page OUT=/tmp/progress-a`. Repeat on the
reproduced inputs. Compare with
`make compare OUT=/tmp/progress-a REPEAT=/tmp/progress-b`.

[Independent reconstruction](../dev/verify_progress.py)
[checked the gates, clocks and sampled CPU forecasts](/home/user/data/research/llm-fundamentals/exp_00119/full.log).
The [repeat](/home/user/data/research/llm-fundamentals/exp_00119/compare.log)
checked all saved trajectories. [17 tests](/home/user/data/research/llm-fundamentals/exp_00119/tests-after.log)
and the [CUDA suite](/home/user/data/research/llm-fundamentals/exp_00119/cuda-after.log)
passed before and after. [Chromium](/home/user/data/research/llm-fundamentals/exp_00119/browser.log)
checked 1,280 settings at each of five widths.

[Source hashes](/home/user/data/research/llm-fundamentals/exp_00119/source.sha256) · [Result hashes](/home/user/data/research/llm-fundamentals/exp_00119/results.sha256)
