# F438 · Forcing a route to the name recovered 54 interrupted pairs net

**Access diagnostic passed.**
[Plan](../tasks/00426-recsa-force.md) · [Checks](../tasks/00426-recsa-force.json)
· [Intervention](../dev/recsa_access.py) · [Study](../dev/recsa_force.py)
· [Tests](../dev/test_recsa_force.py) · [CPU audit](../dev/audit438.py)
· Source `61b26e97` · `exp/00438`
· [Scores](/home/user/data/research/llm-fundamentals/exp_00438/001_force/verified.json)

**Knowing which eight-token group to open was enough to recover
55 of 128 interrupted pairs at 4,096 positions.** Free search
solved one. Even with this help the reader missed 73 pairs.
The precise address is privileged and unavailable in deployment.

## Touch only the final query

Use the [F431](../00431-recsa-distance/README.md) text, swaps and
frozen F420 Learned reader. Leave every prefix position alone.
At the query predicting the next name, replace the fused walk
in each layer and head with the same calculation in PyTorch.
Score keeps the current group and ranks the rest as before.
Exact also forces the ancestor containing the edited name at
each level. Sham does the same for the position 32 tokens away
in the same 64-token parent, flipping bit five of the address.
Sham thus gets a very good region hint. The other candidates
still compete by score. The mixture uses the original weights
and the reader must independently favor each swapped answer.
The number of scored candidates is identical in each condition.

| Positions and placement | Score | Sham | Exact | Exact minus Score | Exact minus Sham |
|---|---:|---:|---:|---:|---:|
| Original 1,024 | 88 | 92 | 92 | +4 [0, 9] | 0 [−7, 7] |
| Lead 4,096 | 81 | 89 | 88 | +7 [1, 13] | −1 [−10, 8] |
| Lead 16,384 | 77 | 82 | 86 | +9 [4, 15] | +4 [−2, 10] |
| Gap 4,096 | 1 | 15 | 55 | +54 [43, 65] | +40 [29, 51] |
| Gap 16,384 | 1 | 5 | 45 | +44 [34, 55] | +40 [30, 50] |

Counts out of 128. Intervals resample complete pairs 5,000 times,
seed 4381. All 640 free-search decisions matched F431. Extra
stories came before the passage in Lead and interrupted it in Gap.

Sham still let some head see the exact token in 75 of 256 Gap
prompts at 4,096 and 54 at 16,384. Exact exposed every one.
For Exact the strongest head assigned on average 8.33% and
6.83% to the name at the two distances. The median shift in
preference went from zero bits to 2.71 and 2.33. The token
itself received no artificial weight. This identifies a useful
place to intervene without establishing a way to find that place.
[F441](../00441-recsa-locate/README.md) tests content lookup.

## Verification

Use GPU 0 and F431's archives, F146 CACHE and a fresh OUT with
the [Makefile](Makefile). Run `make test preflight`, inspect and
admit, then `make run verify`. All six groups passed, including
swapping the hidden answer, forcing a branch already selected
and preserving prefix coverage. Fresh-process replay matched the
archive. The CPU audit verified addresses, work, paired effects
and decisions. Both development suites passed. F435 shared the
GPU. No timing claim. One frozen reader and reused open questions.
