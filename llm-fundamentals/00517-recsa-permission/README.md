# F517 · Nearby evidence protected more intact answers

**Both retention tests passed. Neither combined gain reached ten.**
[Plan](../tasks/00505-recsa-permission.md) · [Checks](../tasks/00505-recsa-permission.json)
· [Decision](../dev/recsa_allowread.py) · [Tests](../dev/test_recsa_allowread.py)
· [CPU audit](../dev/audit517.py) · Source `34275277` · Tag `exp/00517`
· [Data](/home/user/data/research/llm-fundamentals/exp_00517/001_permission/verified.json)

**Blend kept 285/295 original intact wins and 87/88 recovered
interruptions.** That is nine more combined wins [2, 16] than
always using the earlier proposal. Equal weights finished one win
behind Blend. Exchanging Blend's weights across stories produced
exactly the same total. There is little evidence for using these
specific confidence scores to mix distributions.

## Change only the permission

Replay all 384 open story pairs from [F516](../00516-recsa-transferage/README.md)
with each of two placements of 15,360 filler IDs. Group opens
eight keys at an apparent distance of 128. Local denotes the
unchanged Age4, which still sees older averages. Both readers
receive the question time. Score a pair only when each edit favors
its own name. Count the two placements separately.

Use [F452](../00452-recsa-unseen/README.md)'s stored cosine for
the content tree winner at least 512 positions away and the highest
local score among detected mentions 56–511 positions back. The same
masked inputs give the same scores for both edits. Choose takes
Group if the distant score is higher. Blend gives it the sigmoid
of the difference divided by .07. Rotate and Displaced move those
decisions and weights by half a panel within each placement.
The rule never receives the correct answer or a placement flag.

| Method | Intact /384 | Same /295 | Interrupted /384 | Same /88 | Combined /768 |
|---|---:|---:|---:|---:|---:|
| Local | 295 | 295 | 0 | 0 | 295 |
| Group | 277 | 274 | 88 | 88 | 365 |
| Choose | 287 | 285 | 83 | 83 | 370 |
| Rotate | 286 | 284 | 71 | 71 | 357 |
| Blend | 287 | 285 | 87 | 87 | 374 |
| Displaced | 288 | 287 | 86 | 86 | 374 |
| Equal | 286 | 285 | 87 | 87 | 373 |

Choose used Group on 170 intact and 337 interrupted questions.
Blend's mean weights were .441 and .843. Relative to Group, Choose
gained five combined wins [−2, 13]. Against Rotate, Choose gained
13 [2, 23], passing its separate assignment test. Blend gained zero
[−7, 7] against Displaced. Paired intervals resample 192 rotation
pairs 5,000 times, keeping both placements and directions together.

## Limits and verification

The half-panel rotation swaps the original 192 cases from F228
with 192 from F242. Story difficulty could help explain the
difference. [F518](../00518-recsa-stratify/README.md) reassigns
hard choices within each stratum. The distant and recent pools
differ by placement. Every correct name was available somewhere,
so the test says little about a completely missing source.

Choose gave both correct first choices against the full vocabulary
on 148 intact and 30 interrupted stories. The archive lacks full
vocabulary distributions for either mixture. All reported mixes
combine the probabilities of both candidate names exactly. Using
both forecasts has an additional inference cost. A hard choice
can precede the model pass but still requires the local search.

Run `make test preflight run verify OUT=/fresh/directory` with the
listed archives. The source forecasts, selected locations, archived
weights, tie cases and retention boundaries passed. A fresh replay
and independent calculation of probabilities, decisions and paired
intervals agreed. Both development suites passed.
