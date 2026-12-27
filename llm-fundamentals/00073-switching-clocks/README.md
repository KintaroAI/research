# F00073 · Can the predictor learn when to trust recent errors?

**Complete · 2026-12-27** · [Plan](../tasks/00060-switching-clocks.md) · [Code](../dev/switching_clocks.py) · [Independent checks](../dev/check_switching_clocks.py) · [Reproduce](Makefile)

**Faster switching fixed the short-visit loss. Adaptation missed its target.**
On 32-character visits, the old rule cost about 0.023 bits per character
against an equal blend. A faster fixed rule saved 0.042. Learning which
rule to trust saved 0.044. A simple average of all three rules did best
on those short visits, saving 0.047.

When visit lengths changed without warning, the adaptive rule reduced
its reliance on older errors during short visits. It beat every fixed
rate on all four mixed streams, but the savings of **0.00262–0.00344**
fell below our 0.005 requirement in every case.

[Watch the weights change](/home/user/data/research/llm-fundamentals/exp_00073/comparison.html) · [Scores](/home/user/data/research/llm-fundamentals/exp_00073/summary.json) · [Audit](/home/user/data/research/llm-fundamentals/exp_00073/audit.json)

## What the predictor knows

[F00062](../00062-private-transformers/README.md) saved two versions
of 20,000 independent Transformers. S4 learned Tiny Shakespeare for
four passes. Starting there, G4 learned GPT-4 TinyStories for four more.
Both are frozen here. The last four of eight preceding characters route
to the same model ID in both snapshots. Each predicts the next character
from those eight. We combine their probabilities **before seeing the
answer**.

After every answer, each of the three fixed rules multiplies the two
snapshot weights by their probabilities of that answer, then normalizes. It transfers a fixed
fraction of each weight to the other snapshot before the next prediction.
All start at 50/50.

* **Slow** transfers 1/256, as in [F00070](../00070-identical-endings/README.md).
* **Fast** transfers 1/32. This reduces confidence in whichever model
  was ahead and makes it easier for new evidence to change the preference.
* **Equal** transfers 1/2, returning to a 50/50 blend every time.
* **Average** takes one third of each of these three forecasts.
* **Adaptive** also starts at one third each. After seeing the answer,
  it multiplies each rule's weight by that rule's probability of the
  answer, normalizes, then replaces 1/1024 of the total with equal
  weights. This gives each rule a chance to recover.

We alternate the first 65,536 normalized characters of each open probe,
preserving the order within each text. The first eight characters warm
up the entire stream, leaving 131,064 targets. There are no resets,
source flags or length inputs. Fixed visits of 256 or 32 reproduce
F00070. In the mixed schedules, each quarter uses 16,384 characters
per source. The visits vary around 256 or 32, with lengths between
half and one and a half times the mean. The means alternate each quarter.
**Long** starts at 256, **Short** at 32. Both starting texts use the
same random lengths for each source.

## Overall loss

Lower bits per character are better. S starts with Shakespeare, G with
stories. The last two columns show how much Adaptive saved relative
to Fast and Average respectively. Negative savings mean extra cost.

| Schedule | First | Slow | Fast | Equal | Average | Adaptive | vs Fast | vs Average |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 256 | S | 2.10596 | 2.10119 | 2.19958 | 2.10548 | 2.09702 | +0.00417 | +0.00846 |
| 256 | G | 2.10656 | 2.10182 | 2.19988 | 2.10594 | 2.09754 | +0.00429 | +0.00840 |
| 32 | S | 2.69550 | 2.63008 | 2.67214 | 2.62496 | 2.62834 | +0.00173 | -0.00339 |
| 32 | G | 2.69810 | 2.63275 | 2.67484 | 2.62766 | 2.63107 | +0.00168 | -0.00340 |
| Long | S | 2.39514 | 2.36077 | 2.43151 | 2.36038 | 2.35733 | +0.00344 | +0.00305 |
| Long | G | 2.39368 | 2.35971 | 2.43039 | 2.35881 | 2.35664 | +0.00307 | +0.00218 |
| Short | S | 2.39805 | 2.36458 | 2.43581 | 2.36413 | 2.36173 | +0.00285 | +0.00240 |
| Short | G | 2.39198 | 2.35847 | 2.42931 | 2.35787 | 2.35585 | +0.00262 | +0.00202 |

**Short visits passed** the separate requirement to save 0.005 over
Equal in both 32-character streams. The improvement was uneven.
Adaptive saved 0.09621 and 0.09635 on stories in the two orders but cost
0.00863 and 0.00879 on Shakespeare. The constant Average improved both
sources in both orders.

**Adaptation failed** the mixed-stream target. The other checks passed.
All fixed schedules stayed within 0.005 of the best fixed rate. Against
that same reference on the mixed streams, Adaptive saved 0.00638–0.00747
on Shakespeare and cost 0.00059–0.00129 on stories, below the permitted
0.01 extra per source.

Fast won among the three fixed rules **in every quarter of every
stream**. Even picking the best rate in hindsight for each quarter
therefore gives exactly the Fast score. Adaptive can improve on this by
mixing forecasts and by varying the weights within a quarter. These
results leave little evidence that selecting a different single rate
per quarter is the useful part.

## What changed after a switch?

The first eight predictions after a switch still see characters from the
previous text. That accounts for a quarter of each 32-character visit.
On the first target of a 32-character visit, Slow gave the snapshot
associated with the incoming text only 10.2% on average in both
orders. Fast gave it 20.4%. Adaptive gave it about 24%. Each still
favored the outgoing text.

Below are savings relative to Equal. **Early** is the first eight targets
after each actual change and **later** is the remainder of those visits.
Both omit the initial visit. There were 511 switches at 256, 4,095 at 32
and 2,303 in each mixed stream.

| Schedule | First | Early Slow | Early Fast | Early Adaptive | Later Slow | Later Fast | Later Adaptive |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 256 | S | -0.29908 | -0.11798 | -0.19855 | +0.10637 | +0.10544 | +0.11233 |
| 256 | G | -0.30150 | -0.12934 | -0.19903 | +0.10569 | +0.10510 | +0.11173 |
| 32 | S | -0.28350 | -0.11709 | -0.09422 | +0.06331 | +0.09510 | +0.08979 |
| 32 | G | -0.28770 | -0.11933 | -0.09592 | +0.06479 | +0.09583 | +0.09026 |
| Long | S | -0.28582 | -0.11937 | -0.10643 | +0.08914 | +0.10191 | +0.10378 |
| Long | G | -0.28559 | -0.11926 | -0.10461 | +0.08901 | +0.10144 | +0.10256 |
| Short | S | -0.27950 | -0.11724 | -0.10476 | +0.08963 | +0.10205 | +0.10333 |
| Short | G | -0.27944 | -0.11881 | -0.10625 | +0.08912 | +0.10184 | +0.10284 |

On the Shakespeare-first 32 stream, Fast's advantage over Slow came
from both periods. Reduced early losses contributed 0.04160 bits per
character across the stream and later gains contributed 0.02384, before
accounting for the short initial visit. At 256, early savings of 0.00565
more than covered a later cost of 0.00090. This helps explain how the
faster rule also won on the longer schedule.

## Do the rule weights follow changes in visit length?

Each row gives the mean share Adaptive assigned to **Slow** before
the answer, quarter by quarter. The last two columns give the savings
of Adaptive over Fast on each source across the entire stream.

| Schedule | First | Q1 | Q2 | Q3 | Q4 | S saved | G saved |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 256 | S | 44.3% | 42.3% | 44.3% | 53.3% | +0.00442 | +0.00392 |
| 256 | G | 45.1% | 44.2% | 45.1% | 51.8% | +0.00478 | +0.00379 |
| 32 | S | 1.6% | 1.4% | 1.4% | 1.4% | +0.00935 | -0.00589 |
| 32 | G | 1.6% | 1.5% | 1.3% | 1.4% | +0.00935 | -0.00599 |
| Long | S | 46.1% | 1.9% | 45.4% | 1.7% | +0.00747 | -0.00059 |
| Long | G | 44.5% | 2.2% | 43.5% | 2.1% | +0.00743 | -0.00129 |
| Short | S | 1.9% | 39.3% | 1.8% | 50.6% | +0.00638 | -0.00068 |
| Short | G | 2.0% | 41.9% | 1.9% | 51.0% | +0.00650 | -0.00125 |

In the mixed streams Slow fell to 1.7–2.2% in the short quarters and
received 39.3–51.0% in the long quarters. This shows an adjustment to
forecast quality under changing conditions. It does not establish that
the predictor inferred the length of individual visits.

## Conflicting answers to the same eight characters

We kept intact histories occurring in both open texts with disjoint,
nonempty sets of training answers in the two sources. For each history
we averaged occurrences separately per source, averaged the two sources
equally, then gave each history equal weight. The histories can differ
across schedules. All values after the count are savings over Equal.

| Schedule | First | Histories | Slow | Fast | Average | Adaptive |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 256 | S | 283 | +0.05859 | +0.02187 | +0.06846 | +0.06902 |
| 256 | G | 283 | +0.07294 | +0.02450 | +0.07237 | +0.06122 |
| 32 | S | 176 | -0.10330 | -0.00848 | +0.01103 | +0.00309 |
| 32 | G | 176 | -0.10543 | -0.00953 | +0.01111 | +0.00569 |
| Long | S | 238 | -0.01990 | -0.00840 | +0.03762 | +0.02678 |
| Long | G | 238 | -0.02923 | -0.01208 | +0.03309 | +0.01509 |
| Short | S | 230 | -0.00789 | -0.00097 | +0.04794 | +0.01986 |
| Short | G | 230 | +0.00358 | +0.00446 | +0.05296 | +0.01713 |

On fixed 32-character visits the 176 histories covered 211 Shakespeare and 258
story targets. Fast still lost to Equal on these conflicts, despite
beating Equal on the full stream. Adaptive's small mean gain combined a loss
of 0.02900 and 0.01804 on Shakespeare with a gain of 0.03518 and 0.02942
on stories. Average beat Adaptive on the conflicts in both short streams
and all four mixed streams. Whole-stream improvements alone can hide
a worse forecast on one source.

## Cost and limits

The two snapshots require 629,600,000 bytes of float32 weights plus a
4,251,528-byte shared dispatch table. Each target needs two Transformer
evaluations. All methods use the same forecasts. Adaptive needs only the
two running preferences for Slow and Fast and three rule weights beyond
the eight-character context. Temporary work space and the offline audit
traces are separate. Neither Transformer bank was trained during this test.

For any one fixed rule, Adaptive starts with weight 1/3. The path that
stays on that rule retains a factor of 1 − 1/1024 + 1/3072 at each
transition. Keeping just this contribution bounds Adaptive's excess
cumulative loss at n targets by
`log2(3) − (n − 1) log2(1 − 1/1024 + 1/3072)` bits. At full length this
is at most 0.000952 extra bits per character against the best fixed
rate. That bound covers neither the constant Average nor individual
subgroups. It does not guarantee a gain.

All rates and mixing rules were fixed before this run. These are
two familiar open texts, one training sequence and several dependent
ways of switching. The test measures access to two retained snapshots.
It leaves forgetting within either snapshot and performance on new
texts open. For another trial, keep Fast and Average as inexpensive
controls and require improvement on each source separately.

## Reproduction and verification

Run `make test run verify page OUT=/tmp/F00073` from here on CPU
with the F00062 and F00070 archives under `ROOT`. Use a fresh output
directory. Each stream archive holds both snapshot losses and the
pre-answer G4 weight of Adaptive in scored order.

All 16 tests passed. Two verification runs using local and archived
inputs reproduced the scores and traces exactly. The fixed schedules
matched F00070's texts, both snapshot losses, Slow priors and the Slow
and Equal loss hashes. Independent scalar probability calculations
checked all 1,048,512 scored positions and the bound at every prefix.
Maximum loss disagreement was below 0.000000000001 bits. Literal text
checks reproduced the conflicts and all groups. Full triangular attention
agreed to within 0.000004 bits at 544 sampled positions across both
snapshots. All 48 changes to a target and its future preserved that
target's forecasts and weights. Browser checks covered eight streams
and all 256 intervals per stream at three widths.
