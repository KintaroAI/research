# F478 · Does the learned tree earn its place on a larger bank?

[F472](../00472-subword-lexvote/README.md) confirmed a
combined key and literal vote in two previously studied
panels. Giving the second finalist entirely to literal
overlap had the highest mean saving, but narrowly missed
a missing-source check on one panel. Confirm this direct
choice in fresh retrieval questions and test whether a
standalone lexical search could deliver the same benefit.

## Open transfer

Use open TinyStories shards 41 and 45. Exclude canonical
documents from all other shards, using the established
F376 exclusion-only hash pass. Also exclude previously
selected documents from F228, F235, F242, F325, F329,
F333, F348, F358, F360, F363, F370, F376, F386 and F413.
Verify the candidate pool is disjoint from the F370
fitting and F360 calibration documents and both F472
panels, including distractors. Other work may have
scanned these open shards. Keep the closed exam sealed.
No fitting, calibration or new model training.

Choose one random 352-subword interior window in each
eligible document, leaving at least one token on each
side. Keep its first 128 as a record. Omit 96, observe
96 and forecast the next 32. Also draw random interior
128-ID distractors from stories with at least 194 IDs.
Use one document per role, no blank paragraph break in
any selected span. Reject duplicate records and terminal
64-ID anchors, duplicate observations or targets, and
exact F257 training hits for either record half, the
full observation, the observation plus answer or the
32-token target. Apply both record checks to distractors.

Use fixed independent draws for windows, shuffles, bank
addresses and question orders. Reserve 128 questions per
shard for the supplied-source pilot. Among qualifications
take the largest feasible report size from 3,072, 2,560,
2,048 and 1,536, split equally between shards. Stop below
1,536. Each bank has 49,152 records, double the earlier
size. Half of the active stories per shard are present
and the opposite half absent. Fill both with the same
distractors, equally from each shard. Randomize physical
bank order and question order separately. Keep all exact
IDs, addresses, costs and decisions separately by bank.

## Fixed search and reader

Use the original F370 summed keys, F258 reader, pricing
and soft acceptance mixture. Lock both banks' routes
and prices before using true addresses or target text.
Price two finalists from their terminal 64 IDs and
the observed query. The winner supplies all 128 stored
IDs to the long view. Its initial weight is .75 upon
acceptance or .0625 otherwise. Recent gets the balance.
Update the mixture on each observed answer. Report bits
saved per future subword relative to Recent.

Use the same Cap content builds as
[F460](../00460-subword-pageclose/README.md) up to 12,288
records, then join these chronologically. Search 14
depths with a flat width of 64. Compare 192 individual
keys and retain the original top 16. Score literal
overlap exactly as in F472 across this pool, using the
current bank's document frequencies of distinct subword
IDs and ordered adjacent pairs containing an ASCII letter.

* **Even** sends the two best folded keys to pricing.
* **Literal** keeps the first and chooses the other
  by highest literal score among the remaining 15.
* **Shift** uses Literal's exact procedure but assigns
  the scores to the wrong candidates by F472's nonzero
  shift. This damages the direct vote, unlike F472's
  damaged combined vote.
* **Blend** repeats the sum of literal rank and folded
  rank for the second slot. Transfer evidence only.
* **Rare** uses the [F360](../00360-subword-longrecall/README.md)
  capped inverted lists on the same 128-ID records. Visit
  the first 16 addresses per key for the 16 rarest matching
  events. Score the distinct union by the sum of inverse
  document frequencies for all shared events. The top
  two pass to pricing. Break score ties by address. If
  fewer than 16 candidates are found, append the first
  missing addresses in order to obtain a common pool
  of at least 16. Log every such fallback.
* **RareKeys** uses the same inverted shortlist. Retain
  the first literal finalist. Pick its companion by the
  highest folded score among the next 15, breaking ties
  by physical address. Charge these keys but no tree.

Both tree and inverted options pay the same reader cost
of 1,302 logical positions per query. Report actual search
work separately. Include the 14-level count, lexical
matching and counter updates, capped postings, extra
candidate reads, memory and CPU timings. Distinguish
required from optional cached structures. Use a budget
of ceiling log₂ N addresses per posting and a fixed 16
events if scaling beyond this bank. No GPU timing claim.

## Registered decisions

Keep all arms and both support conditions paired within
each story. Use 5,000 whole-story bootstrap samples and
the 2.5th and 97.5th percentiles. Sample separately
within shards, keeping their equal weights in the
combined estimates. Use seed 4780. Report changes on
each shard as well as on the pooled balanced panel.

1. **Direct vote.** At full size require Literal to gain
   predictive savings over both Even and Shift, with a
   positive lower bound on each gain. Require positive
   point gains on both shards separately. Keep true
   finalist coverage within two percentage points of
   Even and within five at the lower bound. Missing-source
   savings over Recent and over Even must each exceed
   −.001 including their lower bounds. Coverage and
   missing checks apply to the combined panel.
2. **Tree advantage.** Use the same pooled and per-shard
   gain requirements against both Rare and RareKeys,
   requiring the same pooled coverage and missing guards
   against both. A gain is specific to these policies.
   Their retrieval costs differ.
3. **Can an inverted search substitute?** Test Rare and
   RareKeys separately. First require Literal to save
   .010 bits with a positive lower bound or call this
   comparison inconclusive. Require 95% retention of
   its savings and 90% at the paired lower bound. Use
   the pooled coverage and missing limits above relative
   to Literal. This defines approximate predictive
   substitution and does not imply cost parity.

A point failure is negative and an interval failure
alone is inconclusive. These are separate questions.
Report all of them, including negative or inconclusive
outcomes. Report shortlist coverage, correct prices,
acceptance with and without a source, gained and
displaced hits, previous Static margins only as
background and no closed-set claim.

## Qualification

Pin the F472 sources, rule, models and new story origins.
Check support, disjointness, training filters and critical
subgroups before scoring. Require the pilot supplied record
to save at least .02 bits over both rotated and recent
text in each shard. Damage hidden and future inputs to
check causality. Restore earlier Even, Literal and Blend
decisions on F472 records. Validate the doubled hierarchy
against exhaustive search on a small query set. Confirm
a known lexical lookup and a damaged control. Check
synthetic scoring end to end including both shards,
missing support, pairing, costs and every decision gate.
Stop on qualification or verification failure. Replay
with reversed query order. A separate CPU implementation
must reconstruct candidates, prices, evidence counts,
intervals and decisions.
