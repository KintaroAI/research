# F480 · Local layers improved ordinary text and gave up some name recall

**Negative on the primary test. The secondary reach test had no eligible original questions.**

[Plan](../tasks/00468-recsa-layerwise.md) · [Checks](../tasks/00468-recsa-layerwise.json)
· [Local layers](../dev/recsa_blocks.py) · [Runner](../dev/recsa_layerwise.py)
· [Tests](../dev/test_recsa_layerwise.py) · [CPU audit](../dev/audit480.py)
· Source `3d9ccbd4` · Tag `exp/00480`
· [Verified data](/home/user/data/research/llm-fundamentals/exp_00480/001_layerwise/verified.json)

**Local alone had the best ordinary forecast.** It beat the dense
reference by .02452 [.02235, .02666] bits per subword at 4K and
lost 81 of 386 original wins by count. Keeping the first two layers
local and searching in the final two recovered 28 by count over
Local. Putting the tree first instead gave good word costs and
missed the name retention requirement.

## Same practice, different attention

L attends exactly to the preceding 128-ID block and to the current
block through the query. T searches the chronological tree. Every new
reader started from F420 Learned at step 800. Each took the same
16,384 updates over 67,108,864 target predictions as the TTTT
reference in [F435](../00435-recsa-length/README.md). The earlier
800 steps differed for the historical Dense reference. Keep all
learned poolers fixed. A pair requires the reader to prefer the
correct name on both edits, with two possible names.

| Reader | 1K bits | 4K bits | Final 1K | Original /512 | 4K intact /128 | 16K intact /128 | Interrupted 4K / 16K |
|---|---:|---:|---:|---:|---:|---:|---:|
| Dense | 2.08983 | 2.05145 | 2.03152 | 386 | 78 | 17 | 0 / 0 |
| TTTT | 2.12868 | 2.11559 | 2.09278 | 341 | 69 | 63 | 1 / 1 |
| LLTT | 2.11648 | 2.09958 | 2.07744 | 333 | 69 | 71 | 0 / 0 |
| TTLL | 2.07116 | 2.03765 | 2.00862 | 297 | 64 | 65 | 0 / 0 |
| LLLL | 2.06052 | 2.02693 | 1.99618 | 305 | 66 | 66 | 0 / 0 |

LLTT saved .01601 [.01127, .02066] bits over TTTT, below the .03
target. TTLL saved .07795 [.07231, .08371] and Local saved .08867
[.08295, .09470]. Both fell below 90% of TTTT's 341 original wins.
All three missed the practical combination. Results use 5,000 paired
resamples of 16 report windows or of whole stories. One seed and a
reused open panel limit generalization.

## A measurement problem

I included a rule requiring five extra original wins outside Local's
reach. **Zero of the 512 original pairs satisfy that distance.** Four
layers can pass information back four blocks. Adding unrelated stories
before both mentions also leaves this distance unchanged. For those
sets the automated negative reach decision is uninformative. All 128
interruptions at each length did exceed it. Local gave identical
scores across the two edits on every one. All global readers also
struggled. [F495](../00495-recsa-storytime/README.md) checks a
separate long-distance task with shorter positive controls.

## Reproduce

From this directory run `make test preflight run verify CACHE=/path/to/cache OUT=/fresh/directory`
with the F146 cache and listed archives. Checks covered the literal
local mask, gradients, future isolation, initial forecasts and first
updates. A new process replayed saved validations and terminal
forecasts. The CPU audit checked schedules, evidence distance, scores
and decisions. Both development suites passed. The three training
loops recorded 524, 449 and 417 seconds respectively with peak tensor
allocation about 1.43 GB. GPU work overlapped. These timings do not
establish a speed comparison.
