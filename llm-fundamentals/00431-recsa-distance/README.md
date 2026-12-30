# F431 · The tree protected nearby evidence but lost the interrupted story

**Neither reader passed the distant recall test.**
[Plan](../tasks/00419-recsa-distance.md) · [Gates](../tasks/00419-recsa-distance.json)
· [Inputs and scoring](../dev/recsa_interrupt.py)
· [Comparison](../dev/recsa_distance.py) · [Tests](../dev/test_recsa_distance.py)
· [CPU audit](../dev/audit431.py) · Source `26dc91d6` · `exp/00431`
· [Results](/home/user/data/research/llm-fundamentals/exp_00431/001_distance/verified.json)

At the first length where the [F429](../00429-recsa-scale/README.md)
tree was faster than dense, it solved **76 of 128 pairs with the
edited name nearby and zero with the same filler between the name
and its next mention**. Dense solved one nearby and zero interrupted.
The speed result survives. Reliable retrieval across the gap does not.

## Same text, two placements

Take the two frozen [F420](../00420-recsa-adapt/README.md) readers
after 800 continuation updates at 1,024 positions. Use unscaled
10,000-base rotary frequencies and F423 fused inference. Pick
32 medium, 32 far and 64 transfer pairs without replacement from
F258, seed 4311. At each length every pair gets one contiguous
training-text filler. Match it across both edits, placements and
readers. Different pairs use disjoint source offsets. Longer
conditions extend shorter fillers. Incidental names may recur.

* **Lead** puts the filler first. The edited name is still 58–367
  subwords before the answer query, median 201.
* **Gap** cuts into the original passage near the middle of this
  interval. All 128 cuts followed sentence-ending punctuation.
  The name is now 3,072, 15,360 or 64,512 subwords further back.
  Both versions have identical final 1,024 IDs. Any reader of
  that suffix alone must get at least one version wrong.

Score at the query before the answer. Lengths count tensor
positions, including the answer placeholder. At baseline the
visible prefix was 652–1,023 positions and 98 of 128 used the
maximum. Neither answer is exposed before the prediction. A win
requires preferring both corresponding completions after changing
a single earlier name. This is a forced choice under a deliberate
distribution shift. Unmarked interruptions make the intended
continuation ambiguous.

| Placement | Positions | Dense wins /128 | Tree wins /128 | Dense median effect, bits | Tree median effect, bits | Tree opened the name /256 |
|---|---:|---:|---:|---:|---:|---:|
| Original | 1,024 | 82 | 88 | 7.47 | 7.80 | 248 |
| Lead | 4,096 | 24 | 81 | .49 | 6.47 | 247 |
| Lead | 16,384 | 2 | 77 | .06 | 6.04 | 243 |
| Lead | 65,536 | 1 | 76 | .02 | 4.89 | 241 |
| Gap | 4,096 | 0 | 1 | .02 | .00 | 0 |
| Gap | 16,384 | 0 | 1 | .00 | .00 | 0 |
| Gap | 65,536 | 0 | 0 | .00 | .00 | 0 |

Median effect is the signed change in log odds for the two possible
answers divided by two, in bits. In 65,536 Lead the tree retained
73 of its original 88 wins and picked up three. It led Dense by
58.59 percentage points [50.00, 67.19] over 5,000 paired draws
with seed 4312. It opened the exact group for both versions of
119 pairs and solved 75 of those. In Gap, **no answer query at
any tested length** reached the exact earlier token in any head
or layer. Summaries and intervening positions could still relay
information. The two isolated successes at shorter gaps show
why exact opening and answer quality need separate measurements.

Neither reader kept half of its baseline count in the longest
Gap condition, and neither led the other there. Dense also fell
below the 80% nearby threshold. The unscaled extrapolation is
specific to these weights. The result cannot be generalized to
a dense model trained at the tested lengths or with a separately
tuned position scheme. [F435](../00435-recsa-length/README.md)
tests the effect of increasing training length on identical data.

## Verification

With F146 CACHE, the referenced archives and a new OUT, run
`make test preflight` from this [folder](Makefile). Inspect the
evidence and admit before `make run verify`. Use GPU 0, RTX 3090.
All five setup groups passed. Fused or FlashAttention scoring
changed two tree decisions and one Dense decision versus F420
on the full 512. Tracing did not change outputs. Editing the
trailing answer had zero effect in the checked prompts. A second
process reproduced every array exactly. The CPU audit verified
edits, opening addresses, scores, intervals and decisions.
Both development suites passed. All probes are open.
