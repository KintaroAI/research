# F00118 · Can the alarm hear an unfamiliar change?

**Complete · 28 December 2026** · Source `exp/00118` (`878dbfc6`) · [Plan](../tasks/00106-frozen-alarms.md) · [Detector](../dev/frozen_alarms.py) · [Reproduce](Makefile)

**Acting on the first of two alarms caught all 96 changes within
32 passages.**
There were no early alarms and both unchanged streams stayed quiet.
The two signals covered different failures. [F113](../00113-protect-return/README.md)'s
change in winning predictor caught every i/o exchange and missed
every r/s exchange. Rising prediction loss did the reverse and
caught reversed words in 3–6 passages.

**The return from r/s gave neither signal.** This test measures
when a frozen set of predictors could request a backup. It supplies
no evidence about what to save or whether a copy preserves a skill.

[Explore each stream and its crossing windows](/home/user/data/research/llm-fundamentals/exp_00118/001_frozen/comparison.html) · [Scores](/home/user/data/research/llm-fundamentals/exp_00118/001_frozen/summary.json) · [Prefix sums, invitations and crossing flags](/home/user/data/research/llm-fundamentals/exp_00118/001_frozen/)

## Two questions about the same forecasts

Keep the four [F109](../00109-long-absence/README.md) originals frozen at
step zero. In SG they learned Shakespeare then GPT-4 stories before
splitting. GS reversed that order. They had seen i/o exchanges on
older texts. Both orders use seed 2701. H consists of GPT-3.5
stories.

As in F113, supply the preceding 288 ordinary H passages and monitor
the last 32,768. Either leave the whole stream alone or change 16,384
consecutive passages. For k from 0 through 7 start after either
**2,048 × k + 276** or **2,048 × k + 308** ordinary passages.
Then use ordinary H again. The detector sees no boundary or
spelling labels. It knows when monitoring begins.
This gives 16 onsets per change per order. Their histories and
changed intervals overlap. These are coverage checks on one stream.

Use [Table 25](../00102-flexible-routing/README.md) to invite two or
four originals from the prefix. The lowest loss over the first 32
targets wins, breaking ties by lower index. After each passage compare
the latest 32, including the current prefix, with the preceding 256.

- **Winner** asks if an original won at least 24 of the latest 32 and
  fewer than 64 of the preceding 256.
- **Loss** asks if the mean winning prefix loss in bits per character
  rose by more than 0.9375 times its preceding sample standard
  deviation. This is the planned factor of 5 × √(1/32 + 1/256).
  It supplies no calibrated false alarm probability.
- **Either** accepts the first crossing of either threshold. The
  two calculations share the same forecasts.

Only the first alarm counts for the decision. Require zero early
or Plain alarms and detection in the first 64 altered passages of
**every** changed stream. No resets, retries or threshold search.

## First alarms

Entries give timely detections out of 16. Delays count changed
passages up to and including the first alarm from Either.

| Order | Spelling | Winner | Loss | Either | Delay | Median |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| SG | i/o | 16 | 0 | 16 | 24–32 | 27 |
| GS | i/o | 16 | 0 | 16 | 24–30 | 26.5 |
| SG | r/s | 0 | 16 | 16 | 7–25 | 15 |
| GS | r/s | 0 | 16 | 16 | 6–25 | 15 |
| SG | Reverse | 15 | 16 | 16 | 3–6 | 4 |
| GS | Reverse | 12 | 16 | 16 | 3–6 | 4 |

Winner took 73 passages at SG onset 14,644 and 107, 75, 112
and 80 at GS onsets 8,468, 8,500, 10,516 and 10,548 respectively
on reversed words. The other misses were complete silences.
**Only Either passed**, with 37 additional timely detections
relative to Winner. The same two Plain streams supplied the
early history for every change. Their silence does not establish a
false alarm rate on other stories.

### Why the signals separate

Exchange both letters in the context and all targets. For reversal,
reverse letters inside every word of each complete normalized story,
then cut out its original 129-byte passage. Letters at a cut
therefore come from the complete source word. The percentages
average across the 16 altered intervals. For each stream subtract
mean winning loss in the last 256 before onset from the mean in
the first 64 after it. Loss shift is the median difference across
orders and starts in bits per character. The last column shows
the range of the largest eligible win count in any 32-passage
window ending in those first 64.

| Change | Context edited | First 32 edited | All 128 edited | Loss shift | Peak wins |
| --- | ---: | ---: | ---: | ---: | ---: |
| i/o | 10.69% | 10.50% | 10.44% | +0.03241 | 28–32 |
| r/s | 8.19% | 8.25% | 8.30% | +0.85133 | 5–13 |
| Reverse | 64.83% | 64.83% | 65.02% | +3.11991 | 21–30 |

The two exchanges edited similar fractions of text. In the first
64 r/s passages the usual leading original still won **719/1,024**
comparisons in SG and **736/1,024** in GS, counting repeated passages
across starts. No eligible rival came close to 24 wins. Mean loss
rose by at least 0.623 bits per character at every start. With i/o a
different original took **906/1,024** and **923/1,024** respectively.
The peak loss margin stayed below zero at every start. On reversal
Loss always fired first. Reversal edited far more letters than either
exchange, so the design does not isolate familiarity from severity.

### All crossing windows

Each entry counts **crossing windows / new runs** across both orders
and all 16 starts. A run is a contiguous sequence of crossing
windows. A boundary does not restart it. The first 64 are followed
by the remaining 16,320 changed passages and then ordinary H.

| Spelling | Rule | First 64 | Later changed | After return |
| --- | --- | ---: | ---: | ---: |
| i/o | Winner or Either | 1,221 / 34 | 1,040 / 0 | 2,356 / 38 |
| i/o | Loss | 0 / 0 | 0 / 0 | 0 / 0 |
| r/s | Winner | 0 / 0 | 0 / 0 | 0 / 0 |
| r/s | Loss or Either | 1,599 / 37 | 1,534 / 56 | 0 / 0 |
| Reverse | Winner | 606 / 46 | 915 / 51 | 2,237 / 38 |
| Reverse | Loss | 1,939 / 32 | 3,098 / 12 | 0 / 0 |
| Reverse | Either | 1,939 / 32 | 3,098 / 12 | 2,237 / 38 |

No rule crossed before onset or on Plain. Winner crossed again on
all i/o and reversal returns, after 23–30 and 24–30 passages
respectively. On r/s the usual leader often kept winning,
and Loss only tests for an increase. **None of the 32
returns from r/s gave a crossing.** These [return counts](/home/user/data/research/llm-fundamentals/exp_00118/detail.log)
are retrospective diagnostics. No second decision was allowed.

## Invitations and cost

Inviting **all four** confirmed the split. Winner caught 32/32 i/o,
0/32 r/s and 24/32 reversals within 64. Loss caught 0/32, 32/32 and
32/32. Either caught all 96 with no early or Plain alarms. Removing
the mask did not repair the r/s failure. See the
[breakdown by order and start](/home/user/data/research/llm-fundamentals/exp_00118/breakdown.log).

Table 25 would charge **81,994–87,086 prefix calls** per monitored
stream, or 2,623,808–2,786,752 target forecasts. All four would
charge 131,072 calls and 4,194,304 targets. Table 25 saves 34.96%
on average across the 98 streams. History adds 714 SG or 734 GS
calls under Table and 1,152 under all four. These counts exclude
table lookups and arithmetic. The CPU diagnostic cached all four
forecasts for each rendering and order, 1,057,792 prefixes including
history. No moving predictor, optimization, suffix scoring
or probe measurement enters the comparison.

**Next test.** Use Either to save a copy during r/s. Can it win
back ordinary stories without a second alarm? Compare against one
moving learner and charge both prediction and learning.

## Checks and reproduction

The [plan](../tasks/00106-frozen-alarms.md) at `141da6f5` came before
implementation. [Reconstructing whole stories](../dev/shift_text.py)
exposed [11 exact 48-byte matches](/home/user/data/research/llm-fundamentals/exp_00118/overlap.log)
between reversed practice and six reversed H probes. Before scoring,
`51acf89d` set aside H probe indices 61, 164, 214, 238, 344 and
374 across all spellings. All practice stayed intact. The
[recheck](/home/user/data/research/llm-fundamentals/exp_00118/paired.log)
found no overlap with the 506 remaining H probes per spelling or
2,560 older probes. The closed exam stayed sealed.

Against the archived F113 prefixes every invitation and winning
index matched. SG reproduced alarms at 302 and 335 and GS at 303
and 332. Both Plain streams remained silent. The largest absolute
prefix loss discrepancy was 0.00005421 bits per character, below
the planned 0.0001.

The [first audit](/home/user/data/research/llm-fundamentals/exp_00118/initial-stop.log)
stopped on an extra 0.00001 double precision check. One of 7,264
sampled prefixes differed by 0.00001168. This losing original was
outside the invited pair. After inspecting the [discrepancy](/home/user/data/research/llm-fundamentals/exp_00118/precision.log),
`37f1fcd8` documented a verification change. The revised audit
kept 0.00001 on every selected double precision score and used
0.0001 across all sampled double precision scores. It also required
exact single precision replay and a separate full-passage calculation
within 0.00001. No detector or scoring code changed.

The [separately implemented self-audit](../dev/verify_frozen_alarms.py)
reconstructed the text, exclusions, frozen fingerprints, invitations,
charges and alarms. All 7,264 sampled prefix sums matched exactly at
the original precision. Single precision full-passage checks differed
by at most 0.000000283 bits per character. Substituting **all** sampled
double precision scores left every winner and all 19,267,584 crossing
decisions unchanged. The [original evidence](/home/user/data/research/llm-fundamentals/exp_00118/first-compare.log)
matched the fresh run except for source ID.

Use Python 3.12.3, PyTorch 2.10.0+cu128 on CPU with six threads
and NumPy 2.4.2. From this directory with the F102, F109 and F113
archives and the original TinyStories shards 04 and 05, choose
two fresh output directories.

```sh
export OUT=/tmp/f118-first REPEAT=/tmp/f118-repeat
make run verify page
make run verify page OUT="$REPEAT"
make compare
make test
```

The [fresh run](/home/user/data/research/llm-fundamentals/exp_00118/primary.log)
used the original F109 and F113 archives. The
[repeat](/home/user/data/research/llm-fundamentals/exp_00118/repeat.log)
overrode `BASE` and `UP` with their reproductions. The
[comparison](/home/user/data/research/llm-fundamentals/exp_00118/compare.log)
matched all 212 arrays, summary and offline page byte for byte.
All [13 CPU tests](/home/user/data/research/llm-fundamentals/exp_00118/tests-after.log)
passed before and after. No CUDA work was run.
[Offline Chromium](/home/user/data/research/llm-fundamentals/exp_00118/browser.log)
checked all 196 selections at seven widths from 320 to 1,280 pixels.
Use the checksums for [75 source files](/home/user/data/research/llm-fundamentals/exp_00118/source.sha256)
and [archived results](/home/user/data/research/llm-fundamentals/exp_00118/results.sha256).
