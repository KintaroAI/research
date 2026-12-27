# F00079 · Does a shorter history help at whole words?

**Complete · Whole-word criteria failed · 2026-12-27** · [Plan](../tasks/00066-word-boundaries.md) · [Code](../dev/word_boundaries.py) · [Independent checks](../dev/check_word_boundaries.py) · [Reproduce](Makefile)

**The advantage reversed when we kept words intact.** At about 32
characters per visit, allowing shorter histories saved **0.219–0.223
bits per character** on fixed cuts between Shakespeare and TinyStories.
Moving each cut by an average of just **1.41 characters** made the
same rule cost **0.029–0.030 extra**. Both predictors improved in
absolute terms. The one that kept its full history improved more.

[Inspect 36,848 joins offline](/home/user/data/research/llm-fundamentals/exp_00079/comparison.html) · [Scores](/home/user/data/research/llm-fundamentals/exp_00079/summary.json) · [Join analysis](/home/user/data/research/llm-fundamentals/exp_00079/join-types.json) · [Audit](/home/user/data/research/llm-fundamentals/exp_00079/audit.json) · [Checksums](/home/user/data/research/llm-fundamentals/exp_00079/SHA256SUMS)

## What the predictor saw

At the first short switch from Shakespeare (S) to GPT-4 TinyStories
(G), Fixed joined `bour·bap` to `once·upo`. Words joined `ighbour·` to
the same opening. Dots mark spaces. The predictor saw no separator
beyond the spaces already in the text.

We used [F00076](../00076-split-trees/README.md)'s two frozen Detected
trees with [F00077](../00077-hidden-context/README.md)'s original
filters. **Carry** always supplies eight characters. **Age** mixes
18 possibilities, two trees times zero to eight characters since a
possible change. Both start with equal weights at full history. After
observing each answer they update the weights and allow a switch with
probability 1/256. **Equal** always averages the two full-history
forecasts. None sees source labels, cut positions or planned lengths.
We trained nothing and tried no other rate.

Across the 4,095 short S-first switches, Age saved **4.127** bits on
the very first character with Fixed and lost **0.015** with Words.
Before predicting the second character it assigned **52.84%** of its
weight to histories shorter than eight with Fixed, only **6.06%** with
Words. A surprising first letter can make a short history much more
plausible for the next forecast. At whole words the old history often
still made a useful prediction.

## Where the gain went

Positive savings favor Age. Each entry shows **Fixed → Words** in
bits per character against Carry, except the last column which compares
Words with Equal. The first eight and later groups both omit the initial
visit. The overall score includes that visit after a single eight-character
warmup. H is the GPT-3.5 TinyStories passage, absent from the trees'
training and used only to check transfer.

| Pair | Width | First | Overall | First eight | Later | Words vs Equal |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| SG | 32 | S | +0.21919 → -0.02960 | +0.80929 → -0.04999 | +0.02254 → -0.02281 | -0.03133 |
| SG | 32 | G | +0.22274 → -0.02919 | +0.82792 → -0.04827 | +0.02106 → -0.02283 | -0.03042 |
| SG | 256 | S | +0.02894 → -0.00338 | +0.83343 → -0.06016 | +0.00298 → -0.00161 | +0.10223 |
| SG | 256 | G | +0.02961 → -0.00351 | +0.85721 → -0.06176 | +0.00297 → -0.00164 | +0.10204 |
| SH | 32 | S | +0.22288 → -0.02604 | +0.82747 → -0.04274 | +0.02139 → -0.02048 | -0.02319 |
| SH | 32 | H | +0.22201 → -0.02804 | +0.82425 → -0.04801 | +0.02131 → -0.02140 | -0.02599 |
| SH | 256 | S | +0.03019 → -0.00295 | +0.84058 → -0.06094 | +0.00405 → -0.00115 | +0.10632 |
| SH | 256 | H | +0.02985 → -0.00270 | +0.84132 → -0.06471 | +0.00373 → -0.00070 | +0.10664 |

For example, on short S-first SG, Carry's loss fell from 2.43145 to
2.02766. Age went from 2.21226 to 2.05726. Equal went from 2.40813
to 2.02592. The same reversal against Carry appeared on every stream,
including H. These tests reuse passages and are correlated.

| Pair | Width | First | Savings on S, Fixed → Words | Savings on stories, Fixed → Words |
| --- | ---: | --- | ---: | ---: |
| SG | 32 | S | +0.23596 → -0.02181 | +0.20243 → -0.03739 |
| SG | 32 | G | +0.23948 → -0.02149 | +0.20600 → -0.03689 |
| SG | 256 | S | +0.03621 → +0.00311 | +0.02167 → -0.00986 |
| SG | 256 | G | +0.03850 → +0.00291 | +0.02072 → -0.00993 |
| SH | 32 | S | +0.24468 → -0.01918 | +0.20108 → -0.03290 |
| SH | 32 | H | +0.24045 → -0.02055 | +0.20357 → -0.03554 |
| SH | 256 | S | +0.03829 → +0.00324 | +0.02210 → -0.00914 |
| SH | 256 | H | +0.03685 → +0.00345 | +0.02286 → -0.00885 |

- **Short SG failed.** Both orders missed the required 0.02 saving
  against Carry and Equal. Both texts exceeded the permitted 0.01
  extra cost against Carry. More than half the Fixed gain disappeared
  both overall and in the first eight positions in both orders.
- **Long SG stayed within tolerance.** The losses were within 0.005
  overall and 0.01 per source. None of the four SG streams met the
  separate first-eight target of a 0.05 saving or retained half the
  first-eight gain.
- **With no switches**, Age saved 0.007408 on S and cost 0.005160
  on G, narrowly missing the 0.005 limit on G. It cost 0.004328 on H.

## How much came from broken words?

The first check used the two characters visible at each Fixed join.
Each cell below gives **join count / mean saving in the first eight /
contribution to the overall first-eight mean**. For example, 2,626
letter pairs accounted for 0.602 of the 0.809 saving in short S-first
SG. Double spaces explained about 10% of that saving. All Words joins
have a space followed by a letter. The [viewer](/home/user/data/research/llm-fundamentals/exp_00079/comparison.html)
has every width, class and example.

| Short pair | First | Two letters | Letter then space | Space then letter | Two spaces |
| --- | --- | ---: | ---: | ---: | ---: |
| SG | S | 2,626 / +0.939 / +0.602 | 671 / +0.453 / +0.074 | 645 / +0.327 / +0.052 | 153 / +2.181 / +0.082 |
| SG | G | 2,626 / +0.965 / +0.619 | 671 / +0.475 / +0.078 | 645 / +0.324 / +0.051 | 153 / +2.147 / +0.080 |
| SH | S | 2,596 / +0.962 / +0.610 | 670 / +0.442 / +0.072 | 673 / +0.352 / +0.058 | 156 / +2.297 / +0.088 |
| SH | H | 2,603 / +0.957 / +0.608 | 663 / +0.476 / +0.077 | 666 / +0.323 / +0.052 | 163 / +2.177 / +0.087 |

A space then a letter can still start the incoming text in the middle
of a word. **After scoring**, we [checked both original documents](../dev/word_boundaries_page.py)
to see whether either cut actually fell between letters. In short SG
this happened at 3,474 and 3,480 of 4,095 Fixed joins. The next eight
characters at those joins accounted for **78.57% and 78.47% of the
entire stream's saving**. Where both words stayed complete with exactly
one separating space, Age lost 0.05349 and 0.04338 in the first eight
on 315 and 298 joins respectively.

Those percentages describe where the savings occurred. Broken words
were also very common, about 85% of Fixed joins. Moving cuts changes
the local targets, histories and visit lengths together. We cannot
attribute the entire difference to any one of them. Whole words still
join unrelated passages abruptly. For this setting retain Carry as
the baseline. A useful next control would splice two separate passages
of the same source to test whether a change of source matters at all.

## Matching the streams

We first reproduced all four untrimmed F00077 streams, including the
original losses and filter traces. For the matched comparison we kept
each [open passage](../00033-matched-writing/README.md) through the
last space in its first 65,536 characters. This dropped trailing pieces
of 2, 1 and 3 characters for S, G and H. Each source retained exactly
the same bytes in the same order across conditions. Each SG stream
scored 131,061 characters, each SH stream 131,059.

Fixed cut each text every 32 or 256 characters, shortening its last
visit. Words moved each interior cut independently to the nearest
position following a space in the same text, taking the earlier one
on a tie. Alternation then used the same number of visits in both
orders. The switch count and rate per thousand forecasts were identical
within every pair. Mean absolute movement includes cuts that stayed put.

| Pair | Width | Switches | Per 1,000 | Fixed lengths | Words lengths | Cuts moved | Mean / max movement |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SG | 32 | 4,095 | 31.245 | 30–32 | 23–41 | 3,297 / 4,094 | 1.407 / 5 |
| SG | 256 | 511 | 3.899 | 254–256 | 246–264 | 416 / 510 | 1.343 / 5 |
| SH | 32 | 4,095 | 31.245 | 29–32 | 23–41 | 3,266 / 4,094 | 1.411 / 6 |
| SH | 256 | 511 | 3.899 | 253–256 | 246–264 | 411 / 510 | 1.376 / 5 |

## Verification and reproduction

The two packed trees occupy 3,883,576 bytes. Carry adds 8 and Age adds
64, exactly meeting the 3,883,640-byte limit for Age. The input window,
code, temporary arrays and saved traces are separate.

All 10 tests passed. An independent reader rebuilt cuts, labels and
groups and checked packed likelihoods across 2,817,794 scored positions
in 23 streams, including repeated controls. The full double-precision
18-state calculation agreed on all decisions. The worst loss difference
was below 0.00000064 bits against a 0.0001 limit. All 184 mutations of
the target and future preserved the forecast at the changed position.
Offline browser checks passed for 553 settings and all 36,848 displayed
joins.

From this folder, use the archived F00076 and F00077 inputs, open
F00033 passages and the project Python environment. The first command
checks the existing archive. The remaining commands reproduce the
CPU evaluation and viewer in an empty directory.

```sh
make test verify
make run OUT=/tmp/F79-copy
make verify OUT=/tmp/F79-copy
make page OUT=/tmp/F79-copy
```
