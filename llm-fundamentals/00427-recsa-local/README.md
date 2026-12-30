# F427 · Reserving nearby branches traded name recall for better prose

**Both reservations missed the joint target.**
[Design](../tasks/00415-recsa-local.md) · [Checks](../tasks/00415-recsa-local.json)
· [Routing](../dev/recsa_select.py) · [Training](../dev/recsa_local.py)
· [Tests](../dev/test_recsa_local.py) · [CPU audit](../dev/audit427.py)
· Source `b2d1bdf5` · `exp/00427`
· [Verified scores](/home/user/data/research/llm-fundamentals/exp_00427/001_local/verified.json)

Giving recent candidates four places saved .01996 bits per subword
over unrestricted search. That narrowly missed the .020 threshold.
The larger miss was recall. It needed at least 359 complete name
pairs and solved 352. Reserving two places kept 366 but saved less.

## Hold the work fixed

Start each new arm from [F258](../00258-subword-dense/README.md).
Keep the [F415](../00415-recsa-pool/README.md) learned pooling and
the 800 ordered [F420](../00420-recsa-adapt/README.md) batches.
Use 4 × 1,024 targets per step, AdamW with peak rate .00005 and
no decay. F420 supplies the matched Dense and Search references.
All tree heads always open the current node. Near2 and Near4
reserve one or three more slots for recent nodes at every depth.
Early4 forces the earliest three instead. All remaining slots go
to the highest scoring other candidates. All four trees evaluated
exactly the same number of candidates per query, 144 at the end.

| Policy | Medium /128 | Far /128 | Transfer /256 | Total /512 | Earlier ID opened /1,024 | Bits per ID |
|---|---:|---:|---:|---:|---:|---:|
| Dense | 118 | 95 | 164 | 377 | 1,024 | 2.02296 |
| Search | 105 | 95 | 177 | 377 | 988 | 2.12017 |
| Near2 | 106 | 89 | 171 | 366 | 976 | 2.10665 |
| Near4 | 97 | 92 | 163 | 352 | 956 | 2.10021 |
| Early4 | 100 | 88 | 154 | 342 | 919 | 2.18977 |

Pairs require both counterfactual completions. Visibility counts
individual prompts where at least one head at the answer includes
the exact edited token. Dense has every earlier token available.

Near4's 25 lost pairs net gave a change of −4.88 percentage
points [−8.01, −1.76]. Its text savings were .01996 bits
[.01452, .02520] against Search and .08956 [.08282, .09631]
against Early4. Near2 saved .01352 [.00988, .01729] against
Search. Intervals resample 512 pairs or 64 text windows, 5,000
draws, seed 4152. The gain was spread through groups. Near4 saved
.01862 bits in the first two positions and .01588 in the final
two, with the largest gain at offset three. With 256 or more
positions including the query the gain was .02107. The result
gives little reason to single out group boundaries.

## Checks and reproduction

Use the [Makefile](Makefile), F146 CACHE, F415 and F420 archives
and a fresh OUT. Run `make test preflight`, inspect the evidence
and admit, then `make run verify`. Training took 183.8, 180.8 and
185.9 seconds for Near4, Near2 and Early4 on GPU 0, RTX 3090.
All three peaked near 8.82 GiB. These times exclude evaluation.

Two tests and eight gate groups passed. A fresh process replayed
the saved checkpoints and prediction arrays. The CPU audit agreed
on exposures, scores, nine comparisons and group offsets. Both
development suites passed. One start, short contexts and repeated
open questions limit the comparison. No closed exam access. Keep
Search for longer training. The remaining .07724 bits between
Near4 and Dense calls for a different intervention.
