# F558 · Protect strong local forecasts on fresh interrupted stories

[F556](../00556-recsa-nested/README.md) identified two problems.
A local reader that can switch between 32 and 96 recent subwords
already benefits after an interruption. Trying memory on intact
stories cost .00595 against the ordinary 512-ID reader. Test a
conservative version on different stories, using a regular index
with no word list at search time from [F552](../00552-recsa-grid/README.md).

## What can see what

Use 128 pilot and 2,048 reporting stories from open shards 46–48.
Select as in F543 with a new seed. Exclude F543 and F534 document
hashes, all F543 scored suffixes and exact scored windows in F257
train. No change to the F543 placement or filler positions. The
document and suffix change while distractor material and the
artificial interruptions remain familiar. Read 128 consecutive
subwords from each of Intact, Interrupted and Removed. Share the
last 32 visible IDs, targets and background within each triplet.

Freeze the F534 Hard and F435 DenseLong weights. For each history
index the first 15,744 subwords at 1,024 regularly spaced centers
as in F552 Fixed. At the start of each 32 predictions, use only
the last 32 visible subwords to search the F444 similarity tree
with beam eight. Record the eight hits and work. Read the top hit
using the original F554 prompt (128 neighborhood plus last 32),
and predict the block given the true preceding text. Compare the
same displacement and adjacent windows and the same 512/96/32 local
options. Use the true source end as a separate diagnostic only.

## Protected alternative

Use F556 M(A,B,p,n). Start each n predictions with probability p for
B. Issue the mixture, then update each expert's weight in proportion
to its probability for the realized subword.

1. Short = M(Local96,Local32,.5,32). Local = M(Local512,Short,.25,128).
2. Read = M(Local96,Tree,.5,32). Protected = M(Local,Read,.125,128).
3. Replace Tree in Protected with Adjacent or Far. Separately replace
   Read by M(Local96,Tree,.5,128) to carry trust across lookups.
   Recompute F556 Short and Nested as diagnostics on these choices.

Across a 128-ID run, Protected pays at most −log₂(.875) extra bits
versus Local, or −log₂(.875 × .75) extra versus Local512. This limit
does not protect the probability of an individual ID. Report worst
individual and cumulative losses, harms and partition by distance.

## Qualification and decisions

Independently rebuild every story, suffix, exclusion, placement and
bank. Confirm pilot oracle gain over displaced above .015 bits per ID,
manual versus fused logits within .03 mean and .5 maximum as in F554.
Check fixed key windows, causality of queries and forecasts, scalar
versus beam choices and work, duplicated history equivalence, Bayesian
updates, limits and threshold logic. Preserve prompt and index hashes,
addresses, work and costs. Reexecute from scratch and independently
check prices, choices on sample keys, posterior evidence, intervals
and decision on CPU. No closed data.

Use paired whole-triplet bootstrap intervals (5,000 draws, seed 5581).
Require mean Interrupted saving at least .020 bits per ID versus
Local and .010 versus each of the equally protected Far and Adjacent,
each with a positive lower bound. Require the saving versus Local
minus its Removed counterpart at least .010 with positive lower bound.
Require mean added cost versus both Local and Local512 at most .005
on Intact and Removed, including interval upper endpoints. Point
misses are negative, interval-only misses inconclusive. A secondary
test of refreshing Read requires .005 over carrying on Interrupted
and a positive lower bound. Report true-source overlap, gap dependence
and known-address diagnostic separately. Count search and reader work.
Make no deployment, real stream, wall-time or speedup claim.
