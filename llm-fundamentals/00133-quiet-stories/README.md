# F00133 · When will an ordinary stream cause a split?

**Complete · 28 December 2026** · Source `exp/00133` (`1cf003bb`) · [Plan](../tasks/00121-quiet-stories.md) · [Training](../dev/quiet_stories.py) · [Reproduce](Makefile)

**Twice stayed quiet on all twelve ordinary streams. It
missed the 128-passage deadline on four gradual changes.**
All twelve were detected by the seventh Shakespeare example.
Rolling missed the deadline on all twelve and triggered on
one all-story control. Neither passed the strict test. This
study recorded alerts while training a single reader. It
cannot say what a real split would preserve.

[Inspect the twelve pairs](/home/user/data/research/llm-fundamentals/exp_00133/001_quiet/comparison.html) · [Scores](/home/user/data/research/llm-fundamentals/exp_00133/001_quiet/summary.json) · [Events](/home/user/data/research/llm-fundamentals/exp_00133/001_quiet/events.json)

## Replace the shared ordinary material

[F130](../00130-rare-passages/README.md) selected Twice using
streams that shared most of their ordinary text. Here every
trial has a disjoint set of 16,384 passages. Use the two
[F128](../00128-first-shakespeare/README.md) readers trained
from scratch on 32,768 GPT-3.5 TinyStories passages. Retain
their AdamW states. Seed 2702 starts even trials and seed
2703 starts odd trials. Each starts over from that checkpoint.

Draw 196,608 new 129-byte excerpts, one per GPT-3.5 story in
TinyStories shards 10–15. Reject 55,601 that share a 48-byte
fragment with an accepted excerpt, F128 pretraining, open
tests or either F128 live stream. Shuffle them. For each
trial also make a second stream replacing 2,048 stories with
F128's Shakespeare passages in a fresh random order. Begin
after 4,068 ordinary passages. In successive blocks of 1,024
replace 32, 96, 160, 224, 288, 352, 416 and 480 random slots.
Return to ordinary stories for 4,124.

One reader trained on each stream, one AdamW update per
128 targets at rate 0.0001, clip 1. Each forecast precedes
the update. Score two rules on those uninterrupted forecasts.
No labels, announcements, replay, probes or closed exam in
learning or detection. A signal can first affect the following
prediction. The learner here continues unchanged.

- **Twice** requires two passages within 128 for which the
  losses on both the first 32 and last 96 targets exceed
  their own previous 256-passage means by more than three
  sample standard deviations.
- **Rolling** compares the average of the latest 32 suffix
  losses with the mean of the preceding 256 plus 15/16 of
  their sample standard deviation.

## What the first alarm saw

All times count from the beginning of mixing. In trial 05
the negative number marks an ordinary story 30 passages
before that boundary. S counts Shakespeare through the alarm.
Hard counts individual Twice-qualifying passages in each
16,384-story control.

| Trial | First S | S by 128 | Pair triggering Twice | S seen | Eighth S | Rolling | Hard |
|---|---:|---:|---|---:|---:|---:|---:|
| 00 | 7 | 4 | 7, 47 | 2 | 144 | none | 1 |
| 01 | 44 | 2 | 53, 142 | 3 | 365 | none | 3 |
| 02 | 36 | 3 | 69, 141 | 5 | 190 | none | 3 |
| 03 | 7 | 3 | 44, 106 | 3 | 358 | 9648 | 4 |
| 04 | 84 | 1 | 134, 196 | 7 | 244 | none | 2 |
| 05 | 71 | 2 | -30, 71 | 1 | 320 | none | 3 |
| 06 | 10 | 5 | 46, 113 | 4 | 188 | 1085 | 1 |
| 07 | 40 | 4 | 40, 76 | 3 | 305 | none | 2 |
| 08 | 36 | 3 | 36, 138 | 4 | 251 | none | 5 |
| 09 | 8 | 4 | 8, 30 | 2 | 313 | none | 1 |
| 10 | 8 | 5 | 8, 15 | 2 | 173 | none | 1 |
| 11 | 64 | 2 | 64, 119 | 2 | 345 | none | 1 |

**One miss had no second example to detect.** Trial 04
supplied only one by the deadline. The detector still missed
three of the other eleven opportunities. The four late alarms
arrived at 138, 141, 142 and 196. All twelve came within
the first block and by the eighth example, as specified in
the secondary checks. Timely detection remains unconfirmed.

**The alarm can combine unrelated events.** Of the 24
passages triggering Twice, 23 were Shakespeare. On trial 05
a difficult ordinary story and the very first Shakespeare
passage combined. Across the twelve uninterrupted story
streams 27 stories were individually difficult in both
parts. None formed a pair. These streams contain 196,608
ordinary stories, with strongly overlapping windows and
only two starting weights.

**A rising average can be misleading.** Rolling fired on
both versions of trial 03 at passage 13,716, after the
return on the changed version. On the unbroken stream the
last 32 averaged 1.89199 versus a threshold of 1.88332 bits
per character. That is a false alarm. Its one other signal,
on trial 06, came after 1,085 mixed passages.

Per stream each check reuses 2,097,152 target forecasts
and 16,384 updates. No extra forecast cost for either rule.
The next test is to allow real promotion on every mixed
schedule, including the four late arrivals. Score the
learning separately from detection latency.

## Reproduce

[Plan](../tasks/00121-quiet-stories.md) `9a97932a` preceded
training. Use F128 and local TinyStories shards. Run
`make run page verify OUT=/tmp/quiet-a`. Repeat with
reproduced F128 weights, then `make compare OUT=/tmp/quiet-a REPEAT=/tmp/quiet-b`.
The [separate audit](../dev/verify_quiet.py)
[verified](/home/user/data/research/llm-fundamentals/exp_00133/full.log)
all source positions, exclusions, common predictions, 96
checkpoint clocks, sampled double precision forecasts and
both alarms. [All trajectories reproduced](/home/user/data/research/llm-fundamentals/exp_00133/compare.log).
[20 tests](/home/user/data/research/llm-fundamentals/exp_00133/tests-after.log)
passed before and after. Two synthetic fixtures were corrected
before training. One extreme prefix inflated its own future
threshold and a large suffix also triggered Rolling.
[Offline checks](/home/user/data/research/llm-fundamentals/exp_00133/browser.log)
covered 24 views at six widths.

[Source hashes](/home/user/data/research/llm-fundamentals/exp_00133/source.sha256) · [Result hashes](/home/user/data/research/llm-fundamentals/exp_00133/results.sha256)
