# F530 · Checking nearby evidence protected 61 more correct answers

**Passed the matched conflict and retention tests.**
[Plan](../tasks/00518-recsa-decoy.md) · [Checks](../tasks/00518-recsa-decoy.json)
· [Reader](../dev/recsa_decoy.py) · [Search](../dev/recsa_decoy_route.py)
· [Decisions](../dev/recsa_decoy_metrics.py) · [Tests](../dev/test_recsa_decoy.py)
· [CPU audit](../dev/audit530.py) · Source `91737fe2` · Tag `exp/00530`
· [Verified data](/home/user/data/research/llm-fundamentals/exp_00530/001_decoy/verified.json)

Changing only a copied name thousands of subwords back made
the learned caller's reader lose **76 of 296** correct pairs.
Requiring the earlier match to beat the best recent one cut the
loss to **three of 283**. The same rule gave up four of 82 useful
interrupted recalls and often blocked a helpful agreeing copy.

## A misleading memory with the same search score

In all 384 intact [F516](../00516-recsa-transferage/README.md)
stories the true cue is 60–433 subwords behind the prediction.
Keep that cue and the entire recent text. Overwrite 49 subwords
deep in the unrelated prefix with the 24 on each side of the cue
and a name at the center. Use a random center between 2,048 and
8,191, matching the cue's position inside a group of eight.

**Agree** uses the exact visible name. **Conflict** uses the other
edit's visible spelling. This construction uses no answer token.
In the same edit only the copied center changes. Across the two
edits each name plays both roles. Neither locator nor caller
receives a position label, condition, correct name or answer set.
The evaluator supplies the time to score each pair.

The [F441](../00441-recsa-locate/README.md) locator omits the
key's central word and masks other detected names. Thus both
copies give the same search inputs. The remote content tree uses
beam eight among mentions at least 512 positions back. Compare
three ways to use the result against untouched **Local** Age4.

* **Always** replaces one pooled summary by the selected group
  of eight at apparent ages 128 to 121, using F516.
* **Learned** first asks the frozen [F525 caller](../00525-recsa-call/README.md)
  to score the last 32 visible subwords. Use Always above the
  archived −2.21875 cutoff. Otherwise use Local.
* **Guard** adds [F517](../00517-recsa-permission/README.md)'s
  nearby evidence. On a call, require the selected remote cosine
  to exceed every local score from 56–511 places back by more
  than .00001. Ties favor staying local.

**Exchanged** shuffles the extra permission only among Learned
calls in each panel as an offline control, keeping the same
number of accepted reads. Each method decides identically on
the two edits of a story. The alternatives enter scoring only
after the reader forecasts the entire vocabulary.

## Damage with a misleading center

A strict win requires the reader to prefer each name to the
alternative under its own edit. Both first requires each to win
against all 10,000 wordpieces. The first comparison uses Local
on the **same Conflict prefix**, including any damage caused
by the misleading name reaching the pooled summaries.

| Policy | Reads /384 | Opens copied group | Conflict wins | Same /294 | Lost / added | First /768 | Both first | Same /152 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Local | 0 | 0 | 294 | 294 | 0 / 0 | 377 | 152 | 152 |
| Always | 384 | 120 | 216 | 214 | 80 / 2 | 322 | 121 | 117 |
| Learned | 362 | 110 | 220 | 218 | 76 / 2 | 322 | 121 | 117 |
| Guard | 171 | 5 | 280 | 279 | 15 / 1 | 370 | 147 | 144 |
| Exchanged | 171 | 49 | 265 | 263 | 31 / 2 | 351 | 141 | 137 |

Guard preserved 61 [47, 76] more of Local's same strict wins
than Learned and 27 [17, 37] more of its both-first wins.
The net differences in totals were +60 [46, 75] and +26 [16, 36].
Intervals are 95% paired percentiles over 5,000 draws of whole
stories. Exchanged saved fewer original wins at identical read
count. It is one descriptive permutation.

The second comparison changes **only the remote spelling**.
Lost and reversed use Agree as the reference for the same policy.
A reversal favors the wrong name under both edits. Foil first
means a previously both-first pair now has the wrong name first
in both edits.

| Policy | Agree strict | Lost on Conflict | Reversed | Agree both first | Lost on Conflict | Foil first |
|---|---:|---:|---:|---:|---:|---:|
| Local | 294 | 0 | 0 | 151 | 0 | 0 |
| Always | 298 | 82 | 37 | 171 | 50 | 16 |
| Learned | 296 | 76 | 35 | 171 | 50 | 16 |
| Guard | 283 | 3 | 1 | 147 | 0 | 0 |
| Exchanged | 298 | 33 | 12 | 159 | 19 | 7 |

The tree chose the injected center in 100 stories. Another 20
selected a different mention in the same aligned group. Learned
read 92 of the direct matches and 18 of those neighbors. Guard
blocked all 92 direct matches but let five neighbors through.
All three remaining strict losses from the changed name were
in those five reads. No method lost strict pairs from changing
the copied name outside the selected group. The guard cannot
distinguish a helpful confirmation from a contradiction. It sees
the same scores on both.

## Original histories

| Policy | Lead reads | Lead wins | Same /295 | Same both /154 | Gap reads | Gap wins | Gap both first |
|---|---:|---:|---:|---:|---:|---:|---:|
| Local | 0 | 295 | 295 | 154 | 0 | 0 | 0 |
| Always | 384 | 277 | 274 | 142 | 384 | 88 | 31 |
| Learned | 362 | 277 | 274 | 142 | 362 | 82 | 31 |
| Guard | 166 | 287 | 285 | 146 | 319 | 78 | 30 |
| Exchanged | 166 | 286 | 284 | 149 | 319 | 68 | 28 |

Guard cleared the ten-pair protection threshold with a positive
lower bound. It kept over 90% of the same Local wins in Conflict
and Lead on both measures. It also kept 78/82 and 30/31 of
Learned's interrupted successes. The stricter comparison to
Always falls short for Gap strict wins at 78/88. All 78 are
original wins. Conflict Local itself lost one of Lead Local's
295 wins, preserving 151 of the 154 both-first pairs and adding one.

## Costs, checks and limits

Each call to Learned still pays for searching before Guard can
decline. Per altered panel the 362 triggered stories needed
43,538 remote tree comparisons. Guard added 5,387 nearby scores
and 362 repricings of the selected remote key. Numbers count
decisions per pair. The two edits have identical masked inputs
and share the lookup. Evaluating both forecasts offline on both
edits of both altered panels took 3,072 new reader prompts per
pass. The diagnostic implementation also evaluated every eligible
remote score for verification, 246,171 in the shared altered bank
across stories, plus 246,003 Lead and 245,130 Gap. It scored all
local candidates for these checks. Neither embedding, rebuilding
the indexes nor the 32-subword caller is free.

This is a deliberately matched duplicate on reused open stories.
Its exact tie favors the nearby check. It cannot establish how
often real memories conflict or whether the extra refusal helps
ordinary next-word prediction. The latter needs a fresh stream
with no supplied question time and a matched read-count control.

Use the [Makefile](Makefile) with a fresh OUT, the F146 cache,
and listed archives. Expose the RTX 4090 reader and caller first
and the RTX 3090 locator second. Run `make test preflight`, inspect
and admit, then `make run verify`. All original locator cosines
matched exactly. Hidden suffix changes, masked views, alignment,
caller logits, first-batch reader answers and the minimum of 24
triggered copies passed. The original panels use archived F516
predictions. Fresh replay reproduced all new forecasts. Independent
CPU reconstruction, decision checks and both development suites passed.
