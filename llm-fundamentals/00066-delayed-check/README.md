# F00066 · Does a temporary winner still predict well after a gap?

**Complete · Both ordered tests failed · 2026-12-27** · [Plan](../tasks/00053-delayed-check.md) · [Code](../dev/delayed_check.py) · [Independent check](../dev/check_delayed_check.py) · [Makefile](Makefile)

**A second win after a gap eliminated 4,388 of 4,432 early candidates.
Shakespeare still produced a false alarm at excerpt 856.** In the reverse
direction, the first alarm came 81 excerpts into Shakespeare, but the
winning copy had started on TinyStories. Every copy started on the new
text with enough time to complete its check passed in both directions.
The timing and origin of the first alarm remain the problems.

[Inspect individual copies](/home/user/data/research/llm-fundamentals/exp_00066/comparison.html) · [Counts and decisions](/home/user/data/research/llm-fundamentals/exp_00066/summary.json) · [All trajectories](/home/user/data/research/llm-fundamentals/exp_00066/scores.npz) · [Audit](/home/user/data/research/llm-fundamentals/exp_00066/audit.json) · [Checksums](/home/user/data/research/llm-fundamentals/exp_00066/SHA256SUMS)

## What survived the gap?

Choose **First confirmation** in the Shakespeare → TinyStories view.
The copy learned on rows 761–792, skipped 793–824 and beat the frozen
slow table by **111.51 bits** on 825–856. Shakespeare continued through
row 6,144. The improvement was real within that passage.

One character pair explains the first alarm. In the normalized text,
`g → m` occurred 19 times during learning, once in the gap and 36 times
during the check. Each occurrence belonged to *servingman*. The copy
put 29.74% probability on `m` after `g`, against 2.20% for the slow table.
This pair contributed **135.29 bits**. All other pairs together cost the
copy 23.78 bits. The viewer computes these contributions from the saved
comparison and source counts. Looking up the surrounding words was a
diagnostic after scoring.

Choose **Best early check**. Its 384.62 bits included 155.78 from
42 `i → i` transitions in the repeated numeral *iii*. In the opposite
direction, the best check completed before the switch lost 16.16 bits.
A recurring name or numeral can reward a local predictor even after a
32-excerpt gap. A win alone cannot justify committing a permanent branch.

## The first decision

Each stream contained 6,144 excerpts in document order followed by the
first 128 excerpts of the other source. S denotes normalized Shakespeare
and G denotes GPT-4 TinyStories. Rows count from one. New row 1 is
overall row 6,145.

| Direction | First F00063 alarm | First delayed alarm | Confirmed copy’s training rows | Frozen gain | Decision |
| --- | ---: | ---: | ---: | ---: | --- |
| S → G | 140 | 856 | 761–792 | +111.51 bits | Premature |
| G → S | 139 | 6,225 · new 81 | 6,130–6,161 | +246.06 bits | Late false alarm |

The rule required silence through 6,144, then a first confirmation
within 128 excerpts **from a copy started on the new text**. The G → S
copy learned 15 excerpts of G and 17 of S. It met the timing requirement
and failed the origin requirement. Only the observer knows the boundary.
Later confirmations could not rescue either result. We stopped before
both directions of shuffled orders 2701, 2811 and 2841, as planned.

## What happened to the other candidates?

Each candidate is a distinct copy that crossed 64 bits at least once.
Early copies first crossed on the initial text. Mixed copies started on
the initial text and first crossed after the change. New copies started
after the change. Pending includes incomplete learning, gaps and partial
checks. The two early rows per direction describe the same copies.

| Direction | Group and observation time | Crossed | Rejected | Confirmed | Pending |
| --- | --- | ---: | ---: | ---: | ---: |
| S → G | Early at change | 1,609 | 1,548 | 44 | 17 |
| S → G | Early at end | 1,609 | 1,565 | 44 | 0 |
| S → G | Mixed at end | 13 | 0 | 13 | 0 |
| S → G | New at end | 126 | 0 | 33 | 93 |
| G → S | Early at change | 2,823 | 2,779 | 0 | 44 |
| G → S | Early at end | 2,823 | 2,823 | 0 | 0 |
| G → S | Mixed at end | 15 | 0 | 15 | 0 |
| G → S | New at end | 126 | 0 | 33 | 93 |

- The original F00063 winners lost 285.34 and 305.75 bits on their
  later checks, respectively. All 61 early candidates still pending at
  the change eventually lost the comparison under the 64-bit rule.
- The 44 early confirmations on Shakespeare clustered in eight runs of
  consecutive rows. Neighboring checks overlap heavily. The counts refer
  to copies, with just one first alarm per stream.
- The first mixed copies confirmed at new rows 83 and 81. Those 13 and
  15 confirmations all counted as late false alarms.
- In both directions, the copy started at new row 1 confirmed at new
  row **96**, the earliest possible. Its gain was 409.23 bits for S → G
  and 674.53 for G → S. All 33 eligible new start positions per stream
  confirmed. Their gains ranged from 205.23 to 440.83 and 190.76 to
  855.49 bits, respectively. Later starts ran out of time.

## One added rule

We ran the [F00063 detector](../00063-longer-comparison/README.md) on
every excerpt. Its slow table tracks all adjacent character counts over
27 symbols, starting at 0.5 per cell. After 128 excerpts, each excerpt
launches a copy with 512 virtual transitions in the current slow
proportions. All live tables score the row's 128 transitions before
learning them. Live copies last 32 updates.

For any copy that ever saved **more than 64 bits** during those updates,
freeze the copy and its contemporary slow table after update 32. Skip
32 excerpts for that check alone. On the following 32 excerpts, use
the two frozen forecasts, starting the cumulative gain afresh. At the
end, require **more than 64 bits** again. Other live tables keep
learning. The detector receives no source label or change time and
stores no raw text. The observer saves all trajectories separately.

The live arrays occupy 192,712 bytes plus 32 flags of one byte each.
Each frozen pair needs 11,664 bytes. Both streams reached 64 pending
pairs, bringing persistent arrays to 939,240 bytes, excluding Python
objects, counters, scratch space and observer logs. Up to 32 pairs can
be scoring at once alongside 33 live tables. The decision costs more
time and storage than F00063. No Transformer was trained or routed here.
The two ordered streams offer limited evidence about other data.

## Verification and reproduction

All 18 tests passed. A full repeat matched the saved trajectories and
decisions. All 32 ages on 12,352 shared rows matched F00063 byte for
byte. An independent calculation from prefix counts checked 12,544
rows, 4,712 candidates and 145,824 frozen row comparisons. Maximum
absolute differences were below 1.43 × 10⁻¹² bits during learning and
3.70 × 10⁻¹² bits later. All thresholds and decisions agreed. The
offline viewer passed checks of all candidate data and 175 interactive
states, including both directions and desktop and mobile rendering.

From this folder with the same [text files](../dev/matched_text.py),
Python environment and F00063 archive, run `make test verify` to check
the saved experiment. To regenerate in a fresh directory, run

```sh
make run OUT=/tmp/F66-copy
make verify OUT=/tmp/F66-copy
make page OUT=/tmp/F66-copy
```
