# F00068 · Can two learners handle a third source?

**Complete · 2026-12-27** · [Plan](../tasks/00055-third-text.md) · [Code](../dev/third_text.py) · [Makefile](Makefile)

**Yes for these related stories.** With no extra slot, almost every
new update went to the learner that already knew stories. At the end
the pair predicted the new stories better by 0.18880 and 0.17771 bits
per character. The largest loss on any earlier test was 0.00750.
Both random controls stopped early because they forgot Shakespeare.

[Inspect updates and test scores](/home/user/data/research/llm-fundamentals/exp_00068/comparison.html) · [All scores](/home/user/data/research/llm-fundamentals/exp_00068/summary.json)

## What the learners saw

[F00064](../00064-local-split/README.md)'s two final pairs each started
with a single random Transformer. SG learned Shakespeare (S) first and
GPT-4 TinyStories (G) second. GS learned them in reverse. Their branches
formed after a detector noticed the switch. Both have since had 32
return visits. Resume both learners and optimizers in each pair
exactly, carrying their update counts and 0.0001 rate forward.

H is [F00033](../00033-matched-writing/README.md)'s GPT-3.5 TinyStories.
The third source is new to these learners and similar to G. Its 6,144
excerpts have 128 targets each. Present them in one pass, permutation
seed 2703. No replay. Use the same initial pair for three policies.
Frozen never trains. Random gives the update to one learner using a
balanced permutation with seed 2704. Winner updates the learner with
the smaller total loss for that excerpt. No policy sees source IDs.

Both branches forecast each letter. A filter combines probabilities
using past observations with a 1/256 switch probability. Start with equal
odds for the added stream and for each separate open probe. Measures
are in bits per character, equivalent to bits per byte on this alphabet.
Lower loss is better.

## At the stopping points

Frozen gives the starting test costs. S and G each have two separate
tests. H has one. Online is the mean loss on incoming text through the
row shown. The two Random arms stopped at different points. Only
compare Online at equal lengths.

| Start | Policy | Rows | S | Later S | G | Later G | H | Online |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SG | Frozen | 6144 | 2.65322 | 2.60584 | 2.02484 | 1.96074 | 2.03956 | 2.03825 |
| SG | Random | 2048 | 2.91481 | 2.86056 | 2.05579 | 1.97754 | 1.95339 | 1.94967 |
| SG | Winner | 6144 | 2.64961 | 2.60189 | 2.00798 | 1.92171 | 1.85077 | 1.88327 |
| GS | Frozen | 6144 | 2.64121 | 2.58558 | 2.00601 | 1.93511 | 2.00763 | 2.00358 |
| GS | Random | 512 | 2.84802 | 2.79448 | 2.02134 | 1.94208 | 1.95158 | 1.96351 |
| GS | Winner | 6144 | 2.64616 | 2.59308 | 1.98837 | 1.89849 | 1.82992 | 1.86300 |

## Acquisition and retention along the way

Positive H gain means better new forecasts. Old cost is the largest
increase across all four existing probes. The G column counts updates to
whichever learner was best on the original G probe before this run.
This is Live in SG and Saved in GS. These identities are for reporting.

| Start | Policy | Rows | H gain | Old cost | G updates | All updates |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| SG | Random | 512 | 0.05289 | 0.11403 | 242 | 512 |
| SG | Random | 2048 | 0.08617 | 0.26159 | 1013 | 2048 |
| SG | Winner | 512 | 0.06731 | 0.02924 | 512 | 512 |
| SG | Winner | 2048 | 0.12035 | 0.01827 | 2048 | 2048 |
| SG | Winner | 6144 | 0.18880 | -0.00361 | 6144 | 6144 |
| GS | Random | 512 | 0.05605 | 0.20890 | 270 | 512 |
| GS | Winner | 512 | 0.06647 | 0.02004 | 508 | 512 |
| GS | Winner | 2048 | 0.11349 | 0.01398 | 2033 | 2048 |
| GS | Winner | 6144 | 0.17771 | 0.00750 | 6104 | 6144 |

The targets were at least 0.03 H gain and at most 0.03 damage on any
old test at the final endpoint. Winner reached both at every checkpoint
in either order. It sent 100% and 99.35% of the updates to the expected
story learner, exceeding the descriptive 90% criterion. The earlier G
scores improved by 0.01686 and 0.01765 on the original test, and by
0.03903 and 0.03663 on the later one.

Random crossed the 0.15 harm stop on Shakespeare at 2,048 and 512.
Comparing exactly the same prefixes gives the following forecast losses.

| Start | Excerpts | Frozen | Random | Winner |
| --- | ---: | ---: | ---: | ---: |
| SG | 2,048 | 2.03042 | 1.94967 | 1.92554 |
| GS | 512 | 2.00598 | 1.96351 | 1.95067 |

Across all 6,144 excerpts, Winner saved 0.15499 and 0.14058 over Frozen
online. A more demanding future control would always update the story
learner. That would exactly duplicate Winner in the SG run.

## What actually survived

In SG, the Shakespeare learner stayed completely unchanged. The
story learner lost 0.07079 on the original Shakespeare probe, while
the pair improved there by 0.00361. In GS, the Shakespeare learner
received 40 updates and lost 0.00520 on that probe. The story learner
lost 0.04609 there and the pair lost 0.00495. Protection at the level
of the pair can coexist with forgetting inside an individual predictor.

The starting pair already recognized the new text as closer to stories.
Even in Frozen the earlier story learner predicted 6,140 of 6,144
excerpts better in SG and 6,064 in GS. These tests show transfer to a
related source. They do not demonstrate three independent skills or
safe sharing with a conflicting third source.

## Verification

Run `make test run verify page` against F00064's archive. All 19 tests
passed. The existing F00033 and F00040 checks cover cross-split
128-byte matches including H. We verified starting weights, optimizer
clocks, the four inherited scores and the first identical forecasts.
Each update choice was checked against the stored pre-update errors
or independent random schedule. A second full run compared every
trajectory, score, weight and optimizer state. Browser checks covered
592 block selections, including both early stops.
