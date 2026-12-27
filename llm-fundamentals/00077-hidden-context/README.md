# F00077 · Should a source switch also shorten the visible history?

**Complete · 2026-12-27** · [Plan](../tasks/00064-hidden-context.md) · [Code](../dev/hidden_context.py) · [Independent checks](../dev/check_hidden_context.py) · [Reproduce](Makefile)

**Yes on these switches.** Letting a predictor consider shorter histories
saved **0.219–0.223 bits per character** over [F00076](../00076-split-trees/README.md)
at 32 characters per visit. It also beat a 50/50 blend by 0.196–0.201.
At 256 characters per visit it saved 0.029–0.030 over F00076. Both
sources improved in both starting orders. The trees stayed frozen. The
new filter used the remaining 56 bytes of our 3,883,640-byte allowance.

[Step through two switches](/home/user/data/research/llm-fundamentals/exp_00077/comparison.html) · [Scores and traces](/home/user/data/research/llm-fundamentals/exp_00077/summary.json) · [Audit](/home/user/data/research/llm-fundamentals/exp_00077/audit.json)

## An unlikely third o

After 256 characters of Shakespeare, the visible text ended in
`·are·too` and the incoming story began `once·upon`. Dots mark
spaces. Carry always used all eight characters and gave another **o**
just 0.000535% probability. Age gave it 0.02686%, about 50 times as
much. Both considered it very unlikely.

Before seeing **o**, Age had only 0.39% on a change at that exact
character. This small probability allowed a forecast using no old
letters. After seeing **o**, the estimated probability of a switch
at that character rose to 82.7%. For the next letter, **n**, Age
put 98.1% on histories shorter than eight.

The return to Shakespeare was harder. `mill·and` followed by
`·blunt` was still plausible in the old text. Age gave the story tree
over 99% just before **b**. Across those first eight characters it
cost 0.460 extra bits per character versus Carry. The viewer opens
on the first change and lets you step through either one.

## What changed

We used F00076's two Detected trees. The first learned Tiny Shakespeare
and 10,617 eligible story targets before a detector confirmed the
training change. The second learned the remaining GPT-4 TinyStories
targets. Both can predict with zero through eight preceding characters.
At zero the tree uses its general character counts. Each longer
ending, if stored, updates the shorter forecast using the same
[F00059](../00059-packed-branches/README.md) smoothing.

**Carry** tracks which of the two trees predicts well, always supplying
the last eight characters. **Age** tracks both tree and how many
characters preceded the target since a possible change, capped at eight.
The forecast weights all 18 distributions before seeing the answer.
For speed the scorer reads only the entry for the observed character.
The causality checks reconstruct all 27 alternatives at selected points.

1. Begin with equal weights on the two full histories.
2. After each answer, multiply each state's weight by its probability
   of that answer and normalize.
3. If the text stays, increase the history length by one up to eight.
   If it changes, switch trees and start with zero history. Keep both
   possibilities, using the same 1/256 chance of change as Carry.

Only the amount of context under a hypothetical switch changes in the
primary comparison. No rule sees a source, duration or boundary flag.
The filter runs continuously, including at the real changes. The same
first 65,536 characters per open probe are interleaved in chronological
blocks. Eight warm-up characters at the very beginning leave 131,064
scored targets per stream. S and G indicate Shakespeare or stories first.

## The primary comparison passed

Lower bits per character are better. Equal always averages the two
full-context trees. Pooled uses one tree with the entire storage budget.
The last three columns are savings from using Age. Positive favors Age.

| Visit | First | Pooled | Equal | Carry | Age | vs Carry | vs Equal | vs Pooled |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 256 | S | 1.96729 | 2.01786 | 1.91479 | 1.88589 | +0.02889 | +0.13197 | +0.08139 |
| 256 | G | 1.96837 | 2.01873 | 1.91576 | 1.88613 | +0.02963 | +0.13260 | +0.08224 |
| 32 | S | 2.47982 | 2.40818 | 2.43149 | 2.21227 | +0.21923 | +0.19591 | +0.26755 |
| 32 | G | 2.48629 | 2.41495 | 2.43645 | 2.21373 | +0.22273 | +0.20122 | +0.27256 |

At 32 the target was a saving of 0.02 against each of Carry and Equal
in both orders. At 256 the allowed cost versus Carry was 0.005. Neither
source could cost more than 0.01 extra on any stream. All checks passed.

## Where it helped

Savings below use Carry minus Age. **First eight** and **later** omit
the initial visit. **Share** divides the total savings in the first
eight positions after each change by the entire stream's savings.
**Flips** count changes of the higher-weight tree, assigning ties to
tree 1. Both predictors always mix probabilities.

| Visit | First | S | G | First eight | Later | Share | Switches | Carry flips | Age flips |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 256 | S | +0.03621 | +0.02158 | +0.83205 | +0.00298 | 89.8% | 511 | 3,249 | 3,265 |
| 256 | G | +0.03853 | +0.02072 | +0.85768 | +0.00297 | 90.3% | 511 | 3,198 | 3,274 |
| 32 | S | +0.23595 | +0.20250 | +0.80940 | +0.02255 | 92.3% | 4,095 | 7,331 | 7,167 |
| 32 | G | +0.23946 | +0.20599 | +0.82787 | +0.02107 | 92.9% | 4,095 | 7,338 | 7,138 |

The first eight positions contributed about 90–93% of the improvement.
The very first character alone contributed about 57–61%. First-eight
savings passed the separate 0.05 threshold everywhere. Even with the
better scores, the preferred tree changed far more often than the
source. Treating those changes as detected boundaries would overcount.

**How soon did the model react?** Each percentage below is the mean
probability assigned to a history shorter than eight, before scoring
the specified target in the new visit. The final column gives the mean
over all later targets starting at position nine.

| Visit | First | 1 | 2 | 3 | 4 | 8 | 9 | Later mean |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 256 | S | 4.1% | 52.9% | 68.8% | 73.6% | 72.3% | 10.1% | 3.9% |
| 256 | G | 4.1% | 53.7% | 68.4% | 73.5% | 71.2% | 9.3% | 4.0% |
| 32 | S | 3.8% | 52.8% | 66.5% | 70.9% | 69.7% | 9.1% | 4.2% |
| 32 | G | 3.8% | 54.0% | 66.9% | 71.1% | 70.4% | 9.7% | 4.3% |

The first target still saw little weight on short histories. The jump
after one answer shows what that answer did for the next prediction.
After eight new characters, full history again usually made sense.
These weights describe the maximum history each state can read. Missing
stored endings can make its effective history shorter still.

## A faster filter

Following [F00073](../00073-switching-clocks/README.md), we also ran
the same pair with a 1/32 switch probability on **every** stream. This
was a separate diagnostic. Gains here compare the two faster rules,
using the same frozen trees and unchanged Equal and Pooled references.

| Visit | First | Carry | Age | vs Carry | vs Equal | vs Pooled | First eight | Later |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 256 | S | 1.91454 | 1.88784 | +0.02670 | +0.13002 | +0.07944 | +0.94181 | -0.00293 |
| 256 | G | 1.91550 | 1.88807 | +0.02743 | +0.13066 | +0.08031 | +0.96560 | -0.00275 |
| 32 | S | 2.36864 | 2.14068 | +0.22795 | +0.26750 | +0.33914 | +0.91525 | -0.00110 |
| 32 | G | 2.37426 | 2.14096 | +0.23330 | +0.27399 | +0.34533 | +0.93814 | -0.00158 |

The faster Age also passed both sets of thresholds. It saved about
0.072–0.073 more than the original Age on short visits, but cost
about 0.002 extra on long visits. Faster Age beat faster Carry on
the first eight targets and lost slightly later on every stream.
Neither rate was selected from the test results.

## Could artificial joins explain the gain?

The experiment splices arbitrary pieces of familiar texts, sometimes
in the middle of a word. Double spaces are impossible inside either
normalized probe. After seeing the scores we regrouped the primary
forecasts by the two characters touching each join. The columns after
the starting text give the number of double-space joins
and their share of total first-eight savings. The rest show first-eight
savings per character against Carry. Exclusion affects only the tally.
The input, prediction sequence and decisions are unchanged.

| Visit | First | Double joins | Share of gain | Two spaces | One space | No spaces | Excluding doubles |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 256 | S | 21 | 11.8% | 2.38595 | 0.48238 | 0.90398 | 0.76546 |
| 256 | G | 25 | 12.6% | 2.21085 | 0.47257 | 0.93303 | 0.78807 |
| 32 | S | 153 | 10.1% | 2.18144 | 0.39136 | 0.93875 | 0.75615 |
| 32 | G | 153 | 9.7% | 2.14690 | 0.39992 | 0.96527 | 0.77668 |

Removing double-space joins from the tally leaves most of the gain.
A splice joining two letters can also be highly improbable, as in
the third **o** above. This experiment cannot separate genuine source
changes from the value of protecting against unusual local text.
A useful next test would switch at word boundaries and include
equally abrupt joins within the same source.

## Storage and verification

The two files occupy 1,941,808 and 1,941,768 bytes, including headers.
Carry adds one eight-byte probability. Age replaces it with **64
bytes**, for exactly 3,883,640. After the initial prediction we store
16 float32 masses at ages one through eight conditional on staying.
Every previous state has the same chance of a switch. Consequently,
each tree's unscaled total is also its probability before switching.
Renormalize after reading, then multiply by the chance of staying. For the two missing
age-zero values use the opposite tree's total times the switch rate.

Storing all 18 masses in double precision would exceed the limit by
80 bytes. Each deployment uses one rate. As in F00076, this accounting
covers stored predictions and persistent filtering state. The eight
input symbols, code, temporary computations and evaluation traces
are separate. This CPU evaluation retains large arrays for checking.
Peak memory during evaluation and tree construction is higher.

Use `make test run verify page OUT=/tmp/F00077` from this directory
with the F00076 archive under `ROOT` and a fresh output folder.
Each stream archive holds per-rate Age losses, the weight on tree 2
and total weight on ages zero through seven in prediction order.

All 16 tests passed, including an exhaustive short path sum.
Verification against local and archived inputs reproduced the scores
and traces. Full-context losses, Carry and Equal matched F00076
exactly. Independent packed lookups agreed on all 9,436,608 observed
symbol probabilities, covering every history length. A separate
18-state double-precision transition matrix checked both rates on
all 524,256 targets. The worst loss difference was below 0.00000047
bits against a 0.0001 limit. All 64 target and future mutations
preserved the full forecast through the changed position. Browser
checks covered 16 example settings and all 32 steps at three widths.
