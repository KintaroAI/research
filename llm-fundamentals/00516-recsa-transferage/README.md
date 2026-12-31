# F516 · A learned address recovered 88 interrupted pairs on other stories

**The primary test passed. The cheaper index fell short of retaining 80% of the same scan wins.**
[Plan](../tasks/00504-recsa-transferage.md) · [Checks](../tasks/00504-recsa-transferage.json)
· [Reader](../dev/recsa_transferage.py) · [Placement](../dev/recsa_deliver.py)
· [Tests](../dev/test_recsa_transferage.py) · [CPU audit](../dev/audit516.py)
· Source `ba7ec07d` · Tag `exp/00516`
· [Data](/home/user/data/research/llm-fundamentals/exp_00516/001_transferage/verified.json)

**The locator found the correct group in 112 of 384 stories. The
reader used it successfully in 88.** The same keys and values at
their actual positions solved zero. Among intact stories the method
kept 274 of the 295 original successes, losing 21 and gaining three.
Only 31 interrupted pairs had both names first in the entire vocabulary.

## Follow the information through two models

Freeze Age4, a four-layer reader trained with 4K context and adapted
at inference to read 16K using [F506](../00506-recsa-aging/README.md).
Use all 384 [F452](../00452-recsa-unseen/README.md) open stories
outside the original 128, each with two edits and two placements of
15,360 other subwords. Lead puts these before both mentions. Gap
puts them between the two mentions. In all cases, supply the question
time. Both edits must favor the corresponding name to be a strict win.

The [F441](../00441-recsa-locate/README.md) locator scores masked
contexts of detected mentions at least 512 positions back. Group
uses [F444](../00444-recsa-index/README.md)'s content tree. Scan
scores every eligible mention. Replay the verified F452 proposals
with identical visible search inputs for both edits. Neither the
answer nor a placement flag enters the choice.

At the question, open the aligned eight-subword group containing
the proposed location. Give its keys positions 128 to 121 places
behind the question and use the actual stored values. This replaces
one pooled summary with the same total prior weight in every head
and layer. GroupOld keeps the original positions. Proposals already
inside the exact band leave the reader unchanged. The age was chosen
in [F511](../00511-recsa-fixedage/README.md) on the first 128 stories.

## What changed

| Reader | Gap /384 | Correct group | First /768 | Both first /384 | Lead /384 | Same Lead /295 |
|---|---:|---:|---:|---:|---:|---:|
| Age4 | 0 | — | 38 | 0 | 295 | 295 |
| GroupOld | 0 | 112 | 38 | 0 | 292 | 292 |
| Group | 88 | 112 | 118 | 31 | 277 | 274 |
| Scan | 103 | 132 | 131 | 35 | 269 | 268 |

First and Both first concern Gap. Group gained 88 [72, 105]
against both controls. It lost 18 [9, 27] intact wins net.
Scan recovered 15 [4, 27] more interruptions and lost eight
[1, 15] more intact wins than Group. Intervals use 5,000 paired
draws over stories. Every Group and Scan hit gave exactly the
same probabilities on the two names and first choices as
[F514](../00514-recsa-confirmage/README.md)'s supplied address.
The supplied address solved 297 pairs. No miss produced a win.

Group used 46,194 remote comparisons versus 245,130 for Scan
across Gap, 18.84%. It retained 79 of Scan's 103 wins, short
of 83 required. This comparison excludes building the index,
embedding the contexts, and the reader. The tree was built
for one visible query. It says little about streaming speed.

## Remaining costs

The experiment uses a specialized name locator and an externally
given time to consult it. All true mentions were eligible in Gap.
A comparable earlier approach reading a whole 49-subword passage
and blending predictions solved 98 with the tree and 118 with
the scan in F452. Its intact counts were 264 and 264. The readers
and their costs differ. [F517](../00517-recsa-permission/README.md)
asks whether a stronger nearby match can limit intact losses.

Run `make test preflight run verify CACHE=/path/to/cache OUT=/fresh/directory`
with the listed archives. Original controls, both placement
reconstructions, truncated search views, local fallback, hidden
suffix edits, frozen weights, fresh replay, independent CPU
recount and both development suites passed.
