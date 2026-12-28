# F00121 · Which copy should learn the remaining error?

**Complete · 28 December 2026** · Source `exp/00121` (`e209266c`) · [Plan](../tasks/00109-teach-residual.md) · [Training](../dev/teach_residual.py) · [Reproduce](Makefile)

**Give the update to whoever predicted the passage better.**
Starting with two identical copies, this sent all 2,048
word reversals to one copy in each prior order. It made
over 3,000 switches per run. After passage 88 in one order
and 167 in the other the assignments matched the source of
every passage, without a source label. When reversals stopped,
that copy received no further updates. Its test performance
held for the next 4,096 passages.

**High error on the first copy was a worse guide.** It found
all the reversals too. But 28 and 27 difficult regular passages
still went to the reversal specialist during its absence.
Reversal loss rose **0.15503 and 0.11916 bits per character**
against a 0.03 limit. One learner on everything lost 1.18123
and 1.25597. A small number of misplaced updates can matter.

[Watch the copies trade places](/home/user/data/research/llm-fundamentals/exp_00121/001_teach/comparison.html) · [Full scores](/home/user/data/research/llm-fundamentals/exp_00121/001_teach/summary.json) · [Checkpoints and assignments](/home/user/data/research/llm-fundamentals/exp_00121/001_teach/)

## The setting

[F120](../00120-map-residual/README.md) discovered how to undo
an r/s exchange, even when some of the text had also changed in
another way. Take its first partial repair in each order and
keep that 27-index map. It correctly exchanges r and s across
inputs and targets. Start the bodies and their optimizers at
[F111 Most](../00111-one-learner/README.md) after 32,768 ordinary
GPT-3.5 TinyStories passages. SG learned Shakespeare before
GPT-4 stories in the earlier history. GS reversed the order.

Use 12,288 fresh excerpts with r/s exchanged throughout.
Among the first 8,192 choose 2,048 random positions without
replacement for reversing letters inside each word as well.
Reverse complete normalized words in the source story before
cropping. The final 4,096 are all regular. The first such
exception came on passage six. The copies get no event labels,
test feedback or announced end. We supplied the chance to
split at the beginning. All methods see the real previous
characters and make one update after all 128 targets.

- **Hard** sends practice to the second copy when the first
  exceeds its earlier ordinary mean plus three sample standard
  deviations on the last 96 targets. F120's preceding 256
  passages give fixed cutoffs of 2.36726 and 2.32154.
- **Winner** trains whoever lost less on all 128. Ties go
  to the first copy. The first passage is a tie. The second
  already separates the copies.
- **Lag** takes Hard's decision one passage late, initially
  using the first copy. This matches the total number of
  second-copy updates exactly here. It needs another run.
- **Single** makes every prediction and update itself.

Each pair starts with equal probabilities for the 96-character
suffix. After scoring each character, multiply each share by
the probability it gave that character and normalize. Reset
every passage. This costs at most 1/96 bits per character above
the better component per suffix. The training assignment is
chosen after predicting. It cannot pick the forecast retroactively.

## What the second copy learned

Counts are **updates to the second copy** out of 6,144 regular,
2,048 reversed and 4,096 regular again. First use is the first
passage assigned to it. Switches count changes in who trained.

| Order | Rule | Regular in mix | Reversed in mix | Return | First use | Switches |
|---|---|---:|---:|---:|---:|---:|
| SG | Hard | 48 | 2048 | 28 | 6 | 3156 |
| SG | Winner | 15 | 2048 | 0 | 2 | 3068 |
| SG | Lag | 1561 | 535 | 28 | 7 | 3156 |
| SG | Single | 0 | 0 | 0 | — | 0 |
| GS | Hard | 43 | 2048 | 27 | 6 | 3150 |
| GS | Winner | 18 | 2048 | 0 | 2 | 3060 |
| GS | Lag | 1559 | 532 | 27 | 7 | 3150 |
| GS | Single | 0 | 0 | 0 | — | 0 |

The first 256 passages contained 76 reversals. Hard assigned
exactly these to the second copy. Winner also assigned it
15 and 18 regular passages before separating. Its last such
mistake occurred early in each run. In the viewer follow
Winner from the beginning to the end of the mixed period,
then select Hard and step through the return.

## Open tests and live forecasts

Test entries are **regular / reversed** in bits per character.
Use 506 paired versions of the same stories at all checkpoints.
Lower is better. The [score code](../dev/teach_score.py)
checks the mixture bound and the planned gates separately.

| Order | Rule | 0 | 256 | 2,048 | 8,192 | 12,288 |
|---|---|---:|---:|---:|---:|---:|
| SG | Hard | 1.68007 / 6.95357 | 1.68941 / 4.17223 | 1.68448 / 2.61275 | 1.67203 / 2.17685 | 1.64722 / 2.33188 |
| SG | Winner | 1.68007 / 6.95357 | 1.68962 / 4.17331 | 1.68448 / 2.61222 | 1.67191 / 2.17556 | 1.64685 / 2.17556 |
| SG | Lag | 1.68007 / 6.95357 | 1.69949 / 5.18415 | 1.73217 / 3.17591 | 1.71237 / 2.47394 | 1.65992 / 3.04417 |
| SG | Single | 1.68007 / 6.95357 | 1.73776 / 4.64904 | 1.74806 / 2.96467 | 1.71262 / 2.34856 | 1.65262 / 3.52979 |
| GS | Hard | 1.63922 / 6.96725 | 1.65221 / 4.13045 | 1.64648 / 2.63237 | 1.62874 / 2.15445 | 1.61841 / 2.27361 |
| GS | Winner | 1.63922 / 6.96725 | 1.65236 / 4.13097 | 1.64648 / 2.62988 | 1.62854 / 2.15296 | 1.61812 / 2.15296 |
| GS | Lag | 1.63922 / 6.96725 | 1.65646 / 5.09397 | 1.68564 / 3.14666 | 1.66515 / 2.49620 | 1.62509 / 3.00329 |
| GS | Single | 1.63922 / 6.96725 | 1.69617 / 4.51450 | 1.69963 / 2.96900 | 1.66335 / 2.37475 | 1.61991 / 3.63072 |

Hard passed acquisition and regular retention in both orders.
It beat Lag on final reversal by 0.71229 and 0.72967 with
slightly better regular loss. Targeting mattered. Hard failed
the reversal retention and final comparison with Winner.
The latter gap was 0.15632 and 0.12065. Neither order gave a
reason to prefer Hard.

The following are **pre-update losses**. Regular and Reversed
are within the mix. The final two columns show progress on
the exception alone. Lag lost to Single during mixed practice.
Single used half the prediction budget. It lost to both
targeted pairs on each full live phase and on both final
tests.

| Order | Rule | Mix | Regular | Reversed | Return | First 256 reversed | Last 256 reversed |
|---|---|---:|---:|---:|---:|---:|---:|
| SG | Hard | 1.90355 | 1.67685 | 2.58366 | 1.65615 | 3.94728 | 2.14351 |
| SG | Winner | 1.90273 | 1.67667 | 2.58092 | 1.65578 | 3.93796 | 2.13997 |
| SG | Lag | 2.05566 | 1.71730 | 3.07074 | 1.67606 | 4.78353 | 2.45213 |
| SG | Single | 2.01352 | 1.72504 | 2.87897 | 1.66945 | 4.42054 | 2.32864 |
| GS | Hard | 1.87426 | 1.64178 | 2.57173 | 1.62440 | 3.94228 | 2.12168 |
| GS | Winner | 1.87306 | 1.64160 | 2.56742 | 1.62411 | 3.92693 | 2.11898 |
| GS | Lag | 2.01528 | 1.67633 | 3.03215 | 1.63915 | 4.62007 | 2.46396 |
| GS | Single | 1.97772 | 1.68411 | 2.85854 | 1.63413 | 4.27918 | 2.33972 |

Individual test losses are **first / second**. The component
on which Winner relied for reversals stayed unchanged on the
return, including its weights, optimizer and forecasts. Hard's
second copy gained on regular text while losing on reversals.
The first copy could not compensate. The rules had slightly
different earlier histories, so their end gap cannot be charged
entirely to the last 28 or 27 choices.

| Order | Rule | Regular 8192 | Reversed 8192 | Regular 12288 | Reversed 12288 |
|---|---|---:|---:|---:|---:|
| SG | Hard | 1.66161 / 3.66560 | 7.00054 / 2.16643 | 1.63680 / 2.86319 | 6.99355 / 2.32146 |
| SG | Winner | 1.66149 / 4.36118 | 6.98969 / 2.16514 | 1.63644 / 4.36118 | 6.98417 / 2.16514 |
| SG | Lag | 1.72368 / 1.73588 | 2.46352 / 2.97355 | 1.65567 / 1.72931 | 3.77424 / 3.03375 |
| SG | Single | 1.71262 / — | 2.34856 / — | 1.65262 / — | 3.52979 / — |
| GS | Hard | 1.61832 / 3.49761 | 7.10110 / 2.14403 | 1.60800 / 2.88634 | 7.20454 / 2.26320 |
| GS | Winner | 1.61812 / 3.93032 | 7.09474 / 2.14255 | 1.60770 / 3.93032 | 7.19116 / 2.14255 |
| GS | Lag | 1.67140 / 1.69562 | 2.48578 / 2.95613 | 1.62253 / 1.68719 | 3.89121 / 2.99287 |
| GS | Single | 1.66335 / — | 2.37475 / — | 1.61991 / — | 3.63072 / — |

## Cost, scope and checks

Each pair forecast 3,145,728 live targets including prefixes.
Single forecast 1,572,864. Each did 12,288 AdamW updates at
0.0001 with norm clipping at 1. A body uses 562,176 weights.
With two moments each, two learners use 13,492,224 bytes at
four bytes per value, apart from clocks, buffers, live state,
gradients and the shared map. Testing each learner adds
647,680 targets. The initial reference and map were inherited.
No replay or other specialists. The closed exam stayed sealed.

This tests very conspicuous exceptions and random interleaving
on one schedule and seed 2701, with two prior orders on the
same text. It does not establish when to branch or whether
more realistic changes produce the same separation. Test
interleaved Shakespeare and stories without changing spelling.

Plan `9248b8a1` preceded code. Using CPU and one PyTorch
thread per worker, run `make run page verify`. Repeat with
reproduced BASE, SINGLE and MAP inputs in a fresh OUT, then
`make compare REPEAT=...` from the first run. The builder
skipped 24 rows after screening 48-byte windows across
renderings and earlier material. The [independent check](../dev/verify_teach.py)
reconstructed the schedule, inputs and assignments, checked
every recorded state and optimizer clock, replayed sampled
forecasts in double precision and recomputed every score
with sequential probability updates.

[Run](/home/user/data/research/llm-fundamentals/exp_00121/run.log) · [Scores by copy](/home/user/data/research/llm-fundamentals/exp_00121/metrics.log) · [Verification](/home/user/data/research/llm-fundamentals/exp_00121/full.log) · [Source hashes](/home/user/data/research/llm-fundamentals/exp_00121/source.sha256)

The [repeat](/home/user/data/research/llm-fundamentals/exp_00121/compare.log) matched the data,
logical checkpoints, arrays, scores and offline page.
All [18 tests](/home/user/data/research/llm-fundamentals/exp_00121/tests-after.log) passed before
and after. [Offline Chromium](/home/user/data/research/llm-fundamentals/exp_00121/browser.log)
checked 40 combinations and all 768 windows at each of six
widths. [Result hashes](/home/user/data/research/llm-fundamentals/exp_00121/results.sha256).
