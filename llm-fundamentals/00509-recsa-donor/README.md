# F509 · Can another story supply the same benefit?

**Negative for a useful gain from the correct history. Equivalent mean loss at width four.**
[Plan](../tasks/00497-recsa-donor.md) · [Checks](../tasks/00497-recsa-donor.json)
· [Bank swap](../dev/recsa_banks.py) · [Runner](../dev/recsa_donor.py)
· [Fixtures](../dev/test_recsa_donor.py) · [CPU audit](../dev/audit509.py)
· Source `00d756f0` · Tag `exp/00509`
· [Data](/home/user/data/research/llm-fundamentals/exp_00509/001_donor/verified.json)

The frozen reader with four previous exact blocks saved **.002122**
bits per subword over a reader using only local text. Swapping the older
summaries with ones from another stream yielded a slightly larger saving.
The identity of that history changed **340 first choices** while producing
no measurable net improvement at the planned tolerance.

## Change only the source of older keys and values

Use [F506](../00506-recsa-aging/README.md) with either one or four
previous blocks of 128 exact IDs plus the visible current block. Age
adds 16 summaries per occupied older scale with a prior of eight
per summary. Donor keeps the same ages, positions, weights, queries
and local input at entry. At every layer it gets the older summary
bank computed independently by Age on another sequence. Its own hidden
states can consequently change in deeper layers. The donor needs a
separate forward pass. Local removes those older groups.

The 28 open 65K blocks each give four contiguous 16K windows. Swap
donors 14 outer blocks apart in each direction. Score the last 512
next IDs per window. The first three windows give 43,008 targets
outside the previous 16K endpoint panel. Score the 14,336 old targets
separately. The paired 95% intervals resample all 14 donor pairs as
clusters 5,000 times, keeping both directions and all windows together.

## Positive savings favor the original history

| Panel | Exact blocks | Age bits | Saved vs Local | Saved vs Donor | Choices changed vs Donor |
|---|---:|---:|---:|---:|---:|
| Other windows | 4 | 2.04996 | .002122 [.000299, .003815] | −.000249 [−.000734, .000245] | 340 |
| Original | 4 | 2.11791 | .004115 [.001472, .006843] | −.000559 [−.001196, .000152] | 131 |
| Other windows | 1 | 2.06265 | .013734 [.010669, .016741] | .001692 [.000741, .002717] | 648 |
| Original | 1 | 2.12750 | .015541 [.010488, .020883] | .001746 [−.000072, .003773] | 238 |

For four blocks the full donor intervals are inside ±.002. Individual
predictions can change substantially. On the other windows the average
absolute change was .02428 bits and the largest harm .45084. For one
block there is a small positive effect in the new panel. The estimate
falls below the .002 usefulness requirement and the interval crosses
that threshold, leaving equivalence inconclusive. Neither width cleared
both usefulness tests.

Several independent short stories can occur in one stream. Older
groups could help set general text statistics or adjust attention
weights. This experiment cannot distinguish those possibilities or
establish whether a particular fact can be recovered across a gap.

## Verification

Run `make test preflight run verify CACHE=/path/to/cache OUT=/fresh/directory`
with the listed archives. Setup reproduced every F506 original endpoint
for Local and Age at both widths. Self-supplied banks, source isolation,
temporal alignment, hidden edits, reverse-order replay, independent CPU
audit and both development suites passed. All weights stayed frozen.
