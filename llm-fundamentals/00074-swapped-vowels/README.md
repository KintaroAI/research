# F00074 · How much spelling conflict can the pair absorb?

**Complete · Both orders failed · 2026-12-27** · [Plan](../tasks/00061-swapped-vowels.md) · [Code](../dev/swapped_vowels.py) · [Makefile](Makefile)

**The same specialization that allowed transfer on ordinary stories
sent conflicting updates to the story learner.** By 512 excerpts
the old story probes cost up to 0.49628 and 0.39969 extra bits per
character. Both were beyond the 0.15 stop. Shakespeare held up in
both competitive pairs. Random updates damaged both old skills.

[Inspect the first 512 updates](/home/user/data/research/llm-fundamentals/exp_00074/comparison.html) · [Measures and controls](/home/user/data/research/llm-fundamentals/exp_00074/summary.json)

## Same stories with two letters swapped

[F00068](../00068-third-text/README.md) presented GPT-3.5 TinyStories
(H) to learners that already knew Shakespeare (S) and GPT-4
TinyStories (G). Use the identical two starting pairs from F00064,
rates, forecasts, optimizer clocks, order, controls and passages.
SG and GS name the earlier order of learning the two texts.

Only in H, exchange every lowercase a and e. We call the result X.
For example, “a little bear” becomes “e littla baer”. This changes
129,942 of 786,432 training targets and 10,881 of 65,536 test targets.
X uses the changed spelling on inputs as well as answers. Neither
learner receives a translation or source name. There is no replay.

Both Transformers forecast every target. A causal filter combines
their probabilities using earlier observations. After each excerpt
of 128 targets, Frozen trains neither learner, Random trains one
according to the same balanced permutation as F00068, and Winner
trains the one with lower loss on that excerpt. The only continuing
arms beyond 512 were the two frozen references.

## All policies at 512

Lower is better, in bits per character. The five middle columns are
separate open tests before any returns. Online scores the same first
512 incoming excerpts before each update, including the early mistakes.

| Prior | Policy | S | Later S | G | Later G | X | Online |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SG | Frozen | 2.65322 | 2.60584 | 2.02484 | 1.96074 | 3.57622 | 3.56455 |
| SG | Random | 2.97687 | 2.94282 | 2.46902 | 2.39978 | 2.32797 | 2.62210 |
| SG | Winner | 2.64743 | 2.60578 | 2.49396 | 2.45702 | 2.20149 | 2.47365 |
| GS | Frozen | 2.64121 | 2.58558 | 2.00601 | 1.93511 | 3.56986 | 3.55267 |
| GS | Random | 3.03515 | 2.99379 | 2.38306 | 2.31699 | 2.26377 | 2.59622 |
| GS | Winner | 2.63628 | 2.58402 | 2.37200 | 2.33480 | 2.15180 | 2.42315 |

## Why a similar allocation can be dangerous

The story learner is the predictor that performed best on the original
G test before any new training. It is Live in SG and Saved in GS. A
positive old cost is damage on the worst of the four old probes. A
positive new gain is the saving against the same frozen pair.

| Prior | New spelling | Story updates out of 512 | Old cost | New gain |
| --- | --- | ---: | ---: | ---: |
| SG | Ordinary H | 512 | 0.02924 | 0.06731 |
| SG | Swapped X | 501 | 0.49628 | 1.37473 |
| GS | Ordinary H | 508 | 0.02004 | 0.06647 |
| GS | Swapped X | 510 | 0.39969 | 1.41806 |

With competition on X the individual story learner lost 0.630 and
0.522 on the original G test. The other learner improved by 0.003
and 0.001 on original S. The pair's partial fallback limited the
damage. Even the smaller losses still failed the early stop. Assigning
an update to the most accurate predictor can be destructive when
**all** predictors are struggling. Absolute error across the pair is
worth checking before deciding to reuse it.

## Verification and scope

Run `make test run verify page` with the F00064 and F00068 archives.
All 22 tests passed. The implementation undoes the transposition,
checks 128-character cross-split matches, verifies the archived order
and clocks and compares all starting S and G scores. The repeat checks
every loss, update decision, score, optimizer state and weight. The
renderer still produces the F00068 viewer byte for byte.

This is deliberately artificial, one fixed letter swap and two source
orders with one initial seed. The frozen pair starts much worse on X
than on H. The size of the gain reflects that headroom. It says little
about recovery after more exposure or a third unrelated natural text.
