# F00083 · Can a broken word look like a change of source?

**Complete · 2026-12-27** · [Plan](../tasks/00070-within-text.md) · [Code](../dev/within_text.py) · [Independent checks](../dev/check_within_text.py) · [Reproduce](Makefile)

**Yes. Just jumping between two halves of one text reproduced about
half the benefit of allowing a shorter history.** With 32-character
cuts, Age saved 0.110–0.113 bits per character over Carry within
sources, versus 0.219–0.225 across sources. At whole words the gain
within sources shrank to about 0.001. Across sources it became a cost
of 0.030–0.031.

Age saved almost the same number of bits on the first character
after a fixed cut in both settings. **What happened next separated them.**
From character nine onward in those visits, Age cost 0.041–0.043 extra
within a source and saved about 0.021 across sources. A bad prediction
can be a reason to reconsider the recent letters even when the same
specialist is still useful.

[Explore matched joins offline](/home/user/data/research/llm-fundamentals/exp_00083/comparison.html) · [Scores and decisions](/home/user/data/research/llm-fundamentals/exp_00083/summary.json) · [Audit](/home/user/data/research/llm-fundamentals/exp_00083/audit.json) · [Checksums](/home/user/data/research/llm-fundamentals/exp_00083/SHA256SUMS)

## One example from the same stories

The [viewer](/home/user/data/research/llm-fundamentals/exp_00083/comparison.html)
opens at the first short jump into the second half of GPT-4 TinyStories.
Dots represent spaces. The next eight characters are `went·for`.

| Preceding eight | Cut | Carry cost for w | Age cost for w | Weight on short histories before e |
| --- | --- | ---: | ---: | ---: |
| `as·a·lit` from stories | Fixed | 27.578 | 13.608 | 99.9996% |
| `e·was·a·` from stories | Words | 6.379 | 6.433 | 1.54% |
| `bour·bap` from Shakespeare | Fixed | 14.021 | 12.689 | 65.53% |
| `ighbour·` from Shakespeare | Words | 4.322 | 4.322 | 0.77% |

After `lit`, a **w** makes a very unusual continuation. Seeing that
letter shifted nearly all of Age's weight to histories shorter than
eight. Moving the cut back to a space let Carry predict **w** much
better. The incoming text starts at the same position in all four
examples here. Changing the cut rule usually moves the incoming
position too.

## The matched comparison

We split each [open passage](../00033-matched-writing/README.md)
at the nearest word boundary to character 32,768. S denotes Shakespeare,
G denotes GPT-4 TinyStories, and 0 and 1 denote the first and second
halves. Each test used two streams.

- **Within** alternated S0 with S1 and G0 with G1.
- **Across** alternated S0 with G1 and G0 with S1.

Starting with the same half index in both streams let us match every
incoming character by its original source and offset, including the
first eight after each join. Within and Across change which text
precedes those targets. The same cuts and forecast policies apply
to both.

We reused [F00076](../00076-split-trees/README.md)'s frozen trees and
[F00077](../00077-hidden-context/README.md)'s unmodified rules.
**Carry** always supplies the previous eight characters. **Age**
mixes 18 possibilities for the tree and the time since a possible
switch, capped at eight. A hypothetical switch changes trees and
clears the history. Both filters start with equal weights at full
history, update after each observation and use a 1/256 switch
probability. **Equal** always blends the two full histories equally.
No flags, timing hints, resets at joins, training or tuning.

Entries show **Fixed → Words**. Positive means Age saved bits per
character against Carry. We pooled by target count. Each stream
warms up on its first eight characters once. The initial visit counts
toward the overall result alone.

| Width | Start | Pairing | Overall | First eight | Later |
| ---: | ---: | --- | ---: | ---: | ---: |
| 32 | 0 | Within | +0.11015 → +0.00107 | +0.56356 → +0.00014 | -0.04094 → +0.00137 |
| 32 | 0 | Across | +0.21890 → -0.03116 | +0.81192 → -0.05749 | +0.02133 → -0.02240 |
| 32 | 1 | Within | +0.11339 → +0.00104 | +0.58431 → +0.00046 | -0.04350 → +0.00127 |
| 32 | 1 | Across | +0.22475 → -0.03007 | +0.83652 → -0.05221 | +0.02096 → -0.02267 |
| 256 | 0 | Within | +0.01366 → +0.00118 | +0.54952 → +0.00619 | -0.00363 → +0.00096 |
| 256 | 0 | Across | +0.02790 → -0.00357 | +0.79837 → -0.06766 | +0.00309 → -0.00157 |
| 256 | 1 | Within | +0.01424 → +0.00111 | +0.55589 → +0.00549 | -0.00313 → +0.00102 |
| 256 | 1 | Across | +0.02826 → -0.00311 | +0.81833 → -0.05394 | +0.00292 → -0.00144 |

For example, on short Within visits starting at 0, the costs for
Carry, Age and Equal were 2.37805, 2.26790 and 2.40611 on Fixed.
They fell to 1.93710, 1.93603 and 2.02569 on Words. The viewer
includes absolute costs for every pairing.

**All planned comparisons passed.** Each pooled pairing and each
individual Within source cleared +0.02 overall at 32 and +0.05 for
the first eight at both widths in both orders. Words retained less
than half on every required measure.

The size comparison was close. Within retained **50.32% and 50.45%**
of the overall Across gain at 32, barely above the 50% threshold.
For the first eight it retained 67.93–69.85% across widths and starts.
Overall at 256, outside that threshold test, the ratios were 48.96%
and 50.41%. The exact fraction looks fragile.

## What triggered the change?

First character savings and the probability of a short history before
the second character use Fixed → Words. A split join cuts through a
word in either original half. The last two columns cover Fixed only.
Share divides the bits saved in the first eight at split joins by all
bits saved in the first eight. Words had zero split joins.

| Width | Start | Pairing | First character | Short before second | Split joins | Share |
| ---: | ---: | --- | ---: | ---: | ---: | ---: |
| 32 | 0 | Within | +4.2483 → -0.0041 | 51.69% → 5.47% | 3,438 | 82.07% |
| 32 | 0 | Across | +4.3263 → -0.0188 | 53.07% → 5.96% | 3,446 | 84.63% |
| 32 | 1 | Within | +4.4064 → -0.0088 | 52.94% → 5.53% | 3,425 | 82.57% |
| 32 | 1 | Across | +4.4552 → -0.0074 | 53.47% → 5.85% | 3,436 | 83.53% |
| 256 | 0 | Within | +4.2088 → -0.0005 | 51.21% → 5.69% | 424 | 77.75% |
| 256 | 0 | Across | +4.0891 → -0.0120 | 51.18% → 5.89% | 425 | 81.69% |
| 256 | 1 | Within | +4.2034 → +0.0027 | 53.03% → 5.93% | 423 | 83.49% |
| 256 | 1 | Across | +4.4363 → +0.0161 | 52.61% → 6.18% | 428 | 81.97% |

The first characters alone contributed +0.133 and +0.138 bits per
character over the entire short Within streams. Everything else
combined cost 0.023 and 0.024. Across sources the first characters
contributed +0.135 and +0.139, and the rest contributed another
+0.084 and +0.086. This is an arithmetic breakdown of the same
forecasts. Split joins were common, and earlier joins affect later
weights. The shares cannot identify an isolated causal effect.

<details><summary>Both component streams in each order</summary>

The left half in each row starts. All columns give Fixed → Words
savings against Carry.

| Width | Halves | Overall | First eight | Later |
| ---: | --- | ---: | ---: | ---: |
| 32 | S0 ↔ S1 | +0.0984 → +0.0081 | +0.4628 → +0.0082 | -0.0230 → +0.0081 |
| 32 | G0 ↔ G1 | +0.1219 → -0.0059 | +0.6643 → -0.0079 | -0.0589 → -0.0053 |
| 32 | S0 ↔ G1 | +0.2219 → -0.0314 | +0.8163 → -0.0556 | +0.0238 → -0.0233 |
| 32 | G0 ↔ S1 | +0.2159 → -0.0309 | +0.8076 → -0.0593 | +0.0188 → -0.0215 |
| 32 | S1 ↔ S0 | +0.1013 → +0.0080 | +0.4772 → +0.0074 | -0.0239 → +0.0082 |
| 32 | G1 ↔ G0 | +0.1255 → -0.0059 | +0.6914 → -0.0065 | -0.0631 → -0.0057 |
| 32 | G1 ↔ S0 | +0.2230 → -0.0303 | +0.8261 → -0.0520 | +0.0220 → -0.0230 |
| 32 | S1 ↔ G0 | +0.2265 → -0.0299 | +0.8469 → -0.0524 | +0.0199 → -0.0223 |
| 256 | S0 ↔ S1 | +0.0184 → +0.0078 | +0.4467 → +0.0224 | +0.0045 → +0.0072 |
| 256 | G0 ↔ G1 | +0.0090 → -0.0054 | +0.6523 → -0.0100 | -0.0118 → -0.0053 |
| 256 | S0 ↔ G1 | +0.0264 → -0.0041 | +0.7681 → -0.0674 | +0.0024 → -0.0022 |
| 256 | G0 ↔ S1 | +0.0294 → -0.0031 | +0.8287 → -0.0679 | +0.0038 → -0.0010 |
| 256 | S1 ↔ S0 | +0.0189 → +0.0075 | +0.4652 → +0.0148 | +0.0047 → +0.0073 |
| 256 | G1 ↔ G0 | +0.0096 → -0.0053 | +0.6466 → -0.0038 | -0.0109 → -0.0053 |
| 256 | G1 ↔ S0 | +0.0290 → -0.0036 | +0.8559 → -0.0481 | +0.0025 → -0.0021 |
| 256 | S1 ↔ G0 | +0.0275 → -0.0026 | +0.7807 → -0.0597 | +0.0034 → -0.0008 |

</details>

## Controls, limits and next question

Using H, GPT-3.5 TinyStories, in place of G gave the same pattern.
H never trained the trees. At 32, Within saved 0.111–0.115 on Fixed
and 0.0012–0.0015 on Words. Across saved 0.219–0.221 and then cost
about 0.028. This diagnostic reuses S. Uninterrupted savings were
+0.00741 on S, -0.00516 on G and -0.00433 on H, matching
[F00079](../00079-word-boundaries/README.md)'s original traces.

A source can contain many writers, characters and stories. These
synthetic jumps establish that changing datasets is unnecessary for
the effect. They leave open whether Age would help with a natural
transition. A useful next comparison would let a predictor discard
recent letters while keeping its current tree. It could then switch
trees only if several subsequent characters support the change.

## Construction and verification

The first halves of S, G and H contained 32,766, 32,766 and 32,765
characters, their second halves 32,768, 32,769 and 32,768. Fixed cuts
each half at multiples of the nominal width. Words moves each cut to
the nearest offset after a space, taking the earlier one on ties.
No characters changed after the common endpoint trim.

| Texts | Width | Targets | Joins | Per 1,000 | Fixed lengths | Words lengths |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SG | 32 | 131,053 | 4,094 | 31.239 | 30–33 | 23–40 |
| SG | 256 | 131,053 | 510 | 3.892 | 254–257 | 249–263 |
| SH | 32 | 131,051 | 4,094 | 31.240 | 29–32 | 23–40 |
| SH | 256 | 131,051 | 510 | 3.892 | 253–256 | 248–263 |

Age used 3,883,576 bytes of trees plus 64 bytes of persistent state,
meeting the exact limit. Carry adds 8 bytes to the same trees. Input
symbols, code, arrays used to check predictions and saved traces are
separate.

The first audit stopped when it compared the full input offsets with
scored offsets that omitted eight warmup characters. We corrected the
audit to check all input offsets before dropping warmup for scores
and added a regression test. The original forecasts stayed unchanged.

All 16 tests passed. A separate packed lookup and double-precision
18-state calculation checked 3,866,034 scored positions across 59
streams, including reused passages. Worst error was below 0.00000063
against 0.0001 allowed. All 80 target sets matched, every decision
agreed and 472 target and future mutations left the current forecast
unchanged. The [offline viewer](../dev/within_text_page.py) passed
1,025 browser checks and covered all 64,456 interleaved joins.

From this directory with the project environment, F00076 and F00079
archives and F00033 open inputs, check the published results or
rebuild in a fresh folder on CPU.

```sh
make test verify
make run OUT=/tmp/F83-copy
make verify OUT=/tmp/F83-copy
make page OUT=/tmp/F83-copy
```
