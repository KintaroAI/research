# F559 · Reading the surrounding 32 keys helped, averaging them lost most of the gain

**Full passed. Mean was negative. Stride was inconclusive.**
[Plan](../tasks/00547-recsa-span.md) · [Checks](../tasks/00547-recsa-span.json)
· [Reader](../dev/recsa_spanread.py) · [Pilot](../dev/recsa_spanpilot.py)
· [Runner](../dev/recsa_span.py) · [Scores](../dev/recsa_spanscore.py)
· [Tests](../dev/test_recsa_span.py) · [CPU audit](../dev/audit559.py)
· Source `f97c9395` · Tag `exp/00559`
· [Verified outcomes](/home/user/data/research/llm-fundamentals/exp_00559/001_span/verified.json)

**At the same retrieved addresses, reading 32 individual keys raised
the saving after interruptions from .01660 to .02355 bits per
subword.** Reading averages of those keys and values in eight
groups of four brought the saving down to .00664. With only
eight attention slots, taking one actual key and value from
each group worked much better than averaging.

| Bits saved per subword vs Age4 | Interrupted | Earlier text removed | Intact |
|---|---:|---:|---:|
| Eight from F552 | .02163 | .00201 | −.00728 |
| Full | .03383 | .00890 | −.00266 |
| Mean | .00792 | .00359 | −.00064 |
| Stride | .02391 | .00321 | −.00655 |
| Protected Eight | .01660 | .00570 | −.00055 |
| **Protected Full** | **.02355** | **.00749** | **−.00020** |
| Protected Mean | .00664 | .00340 | .00011 |
| Protected Stride | .01761 | .00620 | −.00052 |

A positive saving means lower log loss for the same next ID.
Even when the story remained intact and the distant text was
irrelevant, protected Full still cost .00020 extra bits per
subword [.00001, .00038]. All three new readings passed the
mean .001-bit limit on Intact and Removed, including upper
bounds. The protection reserves probability for each subword
and caps any individual loss at .05 bits versus Age4.

## How much depended on the earlier passage?

Part of the gain persists after removing the passage. For each
method subtract its Removed saving from its Interrupted saving.
Then compare that difference with the original Eight. Use the
protected outputs throughout. The thresholds were at least
.001 extra on Interrupted and .0005 extra after this subtraction,
both with positive lower bounds.

| Reading | Extra savings vs Eight on Interrupted [95%] | Interrupted minus Removed | Extra after subtraction vs Eight [95%] |
|---|---:|---:|---:|
| Eight | — | .01090 | — |
| Full | .00695 [.00626, .00765] | .01606 | .00515 [.00443, .00590] |
| Mean | −.00996 [−.01072, −.00922] | .00324 | −.00766 [−.00844, −.00690] |
| Stride | .00101 [.00016, .00185] | .01141 | .00051 [−.00042, .00142] |

Full cleared both thresholds. Stride cleared both point targets,
but the interval after subtraction included zero. Mean lost
.01691 [.01622, .01759] bits per ID against Full and .01098
[.01021, .01172] against Stride on Interrupted. All intervals
use 5,000 paired draws by whole story triplet with seed 5591.

Full and Mean had access to the same original positions. Mean
averages keys before the query selects among groups. It also
averages values before knowing which details the query will use.
The comparison changes both operations together. It cannot say
how much was lost by each one.

## What reached the reader?

| Interrupted | Earlier repeat in positions used / 3,702 | Protected saving per repeat | Per other subword |
|---|---:|---:|---:|
| Eight | 488 | .06993 | .01584 |
| Full | 1,226 | .08202 | .02271 |
| Mean | 1,226 | .02020 | .00644 |
| Stride | 353 | .06317 | .01696 |

This counts positions included in the operation, even when
their contribution goes into an average. As in F543, repeats
must be complete words among the 192 measured candidates and
appear in the earlier passage. They account for only about
2.5% of Full's additional saving over Eight after interruptions.
Other subwords may repeat without meeting this definition.
These labels are evaluated after prediction.

## Reliability and first choices

| Protected reading | Interrupted fixed / lost | Removed fixed / lost | Intact fixed / lost |
|---|---:|---:|---:|
| Eight | 838 / 663 | 731 / 616 | 676 / 727 |
| Full | 899 / 608 | 715 / 582 | 611 / 661 |
| Mean | 598 / 462 | 521 / 484 | 480 / 478 |
| Stride | 823 / 660 | 708 / 618 | 656 / 675 |

Count correct first choices gained and lost versus Age4 out
of 262,144 predictions per layout. Unprotected Full gained
908 net correct first choices after interruption, but 33,283
predictions cost more than .05 extra bits. Its largest single
loss was 5.00 bits. Protected Full gained 291 net choices there.
It harmed 132,084 subwords yet only 51 of 2,048 passages in
aggregate. On Removed it harmed 342 passages and on Intact
1,138. Over a sequence of answers, many small individual losses
can still add up.

## One retrieved address, four chronological views

Reuse [F552](../00552-recsa-grid/README.md) Fixed on exactly the
same 2,048 open TinyStories histories, with all 128 consecutive
questions per story. The earlier story was moved 3,072, 7,168,
11,264 or 15,360 subwords back in Interrupted. In Removed, filler
replaced that passage. In Intact, the story remained continuous
and recent. Each layout uses its own frozen Age4 cost as baseline.
The last two controls have identical locator queries and old banks.

Keep all 128 saved choices per document. Each came from a search
over 1,024 evenly spaced earlier positions given the last 32
visible subwords. The original key used the 24 surrounding
subwords on each side. The opening is separate from this search.

At the current question q, replace one old mean in all layers.
Keep its total prior weight of eight, the original local band,
and every previous question's unmodified state. The original
selected group of eight has virtual positions q−128 through
q−121. Use the same time shift for all its neighbors. Predictions
use the true preceding text. Global averages score every target,
including ones with no earlier word to retrieve.

| Opening | Positions represented | Prior per slot |
|---|---|---:|
| Eight | Original aligned eight from F552 | 1 |
| Full | Enclosing aligned 32 exactly | ¼ |
| Mean | Eight chronological groups of four, averaging values and individually rotated keys | 1 |
| Stride | Second key and value of each group of four | 1 |

If the old mean spans fewer than 32 positions, every method
retains Eight. This applies to 1,799 of 262,144 Interrupted
questions and 5,931 in each control. On the rest, the original
eight can be in any quarter of the 32. The wider view therefore
has varying amounts of earlier and later context, all completed
before the question.

## Work

| Layout | Wide openings | Positions represented by Full or Mean | Attention slots in Full | In Eight, Mean or Stride |
|---|---:|---:|---:|---:|
| Interrupted | 260,345 | 8,345,432 | 8,345,432 | 2,097,152 |
| Each control | 256,213 | 8,246,264 | 8,246,264 | 2,097,152 |

These are logical counts for the replacements per layer and head.
The ordinary history and the rest of the scores still cost work.
Averaging requires access to all 32 underlying positions. Stride
only needs eight. The implementation jointly gathers and rotates
32 entries, then computes all three experimental branches, even
on the short parents where it discards Full's padded rows and
uses the eight-slot result. It pads question projections to retain
the original matrix shape. It reuses the prior locator outputs.
No timing, index maintenance or speedup result follows from this
comparison.

## Qualification and replay

The wider opening was possible for over 97% of each layout,
clearing 90%. Check all 786,432 addresses and group boundaries
against the [F543](../00543-recsa-continuous/README.md) histories.
Holding the original cue address fixed on 64 separate pilot
questions reproduced .571 bits over Age4 and .559 over a
displacement by 64. These met the preregistered .10 thresholds.
Verify the temporal offsets and conserved weight with synthetic
values, including edges and short parents.

On a pilot triplet, compare all 128 offsets, three new readings
and Age4 against separate single-question calls. All 1,536 BF16
logit vectors matched exactly. Changing future text at four
cutoffs per layout did not affect preceding outputs. Check the
[F541](../00541-recsa-floor/README.md) projection and its bound
to 2 × 10⁻¹¹ across the 10,000 outputs. The protected distribution
keeps at least 2^(−.05) times Age4's probability on every subword.

Run the [Makefile](Makefile) with a fresh OUT, F552 archives
and prerequisites. Run `make test preflight`, inspect and admit,
then `make run verify`. The compact record retains the original
BF16 target and peak logits, normalizers, scales, first choices,
sample full outputs and digests of each block. Use the original
F543 baseline and F552 addresses by reference. No training or
closed exam.

Fresh replay reproduced all arrays and digests. The independent
CPU audit verified the positions, reach, costs and decisions.
Both development suites passed.
