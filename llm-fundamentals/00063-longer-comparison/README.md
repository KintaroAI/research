# F00063 · Give temporary branches more time

**Complete · 2026-12-27** · [Plan](../tasks/00050-longer-comparison.md) · [Code](../dev/longer_comparison.py) · [Makefile](Makefile)

**The longer comparison caught all 46 shuffled changes. It also sounded
a false alarm near the beginning of both texts in ordinary reading order.**
Use the detector only in a shuffled trial for now. The four new shuffled
orders in both directions all passed. The 16-update control missed one
of those eight changes.

[See which temporary predictor won](/home/user/data/research/llm-fundamentals/exp_00063/comparison.html) · [All delays and crossing scores](/home/user/data/research/llm-fundamentals/exp_00063/summary.json)

Open **confirm2791-GS-0**. The upper graph tracks the best cumulative
savings in bits. On the 21st new excerpt, a copy old enough to see the
whole change earned the first alarm. The shorter test had already
discarded it. Inspect **ordered-SG-0** and choose First alarm for the
opposite problem.

## One more chance to predict the next character

As in [F00061](../00061-all-phases/README.md), a slow table counts all
observed character transitions. After 128 excerpts, each new excerpt
launches a copy with the same conditional probabilities but only 512
virtual transitions in total. Both forecast the next characters using
their own prior counts. Then both add one excerpt of 128 transitions.
If any copy saves more than 64 bits cumulatively over the slow forecast
the detector signals a change. Only the first crossing counts.

Keep each copy for 32 updates instead of 16. We score 33 tables per
excerpt once full. Arrays use 192,712 bytes including all 32 savings,
excluding workspace, counters and diagnostic logs. Detection is purely
local to adjacent pairs of letters or spaces. It uses no Transformer,
training buffer, known switch time or source ID.

## Shuffled text

S is normalized Shakespeare and G is GPT-4 TinyStories. Numbers count
excerpts from the first row of the new text through the first crossing.
Each row follows 6,144 excerpts of the original source except Shifted,
which removes between 0 and 15 final excerpts. All schedules require
silence on the first text and a crossing within 32 on the next.

| First permutation seed | SG 16 | SG 32 | GS 16 | GS 32 |
| --- | ---: | ---: | ---: | ---: |
| 2701 · Original | 16 | 16 | 16 | 16 |
| 2751 · Shifted, all 16 cuts | 26 | 19 | 17 | 17 |
| 2781 | 17 | 17 | 17 | 17 |
| 2791 | 7 | 7 | Miss | 21 |
| 2811 · New | 10 | 10 | 27 | 19 |
| 2821 · New | 19 | 19 | 32 | 20 |
| 2831 · New | 9 | 9 | 16 | 16 |
| 2841 · New | Miss | 27 | 15 | 15 |

The first 38 schedules already appeared in F00061. On those, the
16-update scores matched the saved arrays exactly. The additional
eight used four new permutations and both directions. There were no
premature crossings on shuffled SG or GS. The shifted cuts share a
prefix and all schedules reuse the same corpora. They do not represent
46 independent changes in arbitrary data.

## What the shuffled test missed

Without the shuffle, the first alarm came at update **140** when starting
on Shakespeare and **139** on TinyStories, long before the first change
at update 6,145. The winning copies were only nine and six excerpts old.
Within a document, neighboring excerpts can predict one another far
better than the global table. A temporary win is insufficient evidence
for storing a permanent skill.

With shuffled G and H, the two sources of TinyStories, neither direction
triggered on the change. The best post-change savings were 26.9 and 5.3
bits. These sources previously benefited from shared learning in
[F00034](../00034-blocks/README.md). The detector has no direct measure
of whether a new branch will be useful. Test that question separately.

## Verification

Run `make test run verify page` with F00061's archive and the same text
files. All 20 tests passed. The full repeat matched the timing, scores,
age arrays and decisions. The [independent scorer](../dev/check_longer_comparison.py)
reconstructed all cumulative savings by subtracting prefix counts.
It checked each shared prefix once, all distinct continuations and every
individual crossing. Scores agreed within 0.0000001 bits. The viewer
passed 200 selections of schedules, zoom and range endpoints as well
as desktop and mobile checks.
