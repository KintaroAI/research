# F532 · Should one match guide the next lookup?

The [F519](../00519-recsa-diversity/README.md) comparison spent
280 scores on one or several independent search trees. Instead
spend half on a first search and use its result to decide where
to spend the other half. Does following the most distinctive words
in a retrieved event or its local chronology bring us to a related
earlier mention? This tests access. The larger draft revision idea
in [Learned summaries](../../LEARNED_SUMMARIES.md#can-a-draft-guide-the-next-memory-search)
stays on the future list.

## Existing reader inputs

Use [F528](../00528-recsa-openings/README.md)'s 192 matched sets of
Early and Later introductions at 16K. This is an open development
panel. Preserve F520 Hard's masked views and F526's stored score
for each memory. The identifying name is blank in both variants.
Build the index before using any question. The router is given
neither the correct location, answer, name, placement nor stratum.
Each question always receives 280 real comparisons of 128 values.
Count postings and arithmetic separately. Report all choices,
including when an earlier clue never reaches the final list.

* **Wide** uses F519's width 16 plus reopening to 280 comparisons.
  **Parallel** uses 140 each on width eight Group and Shuffle.
  Keep F519's layout seeds. If two searches score the same leaf
  twice both payments count.
* All remaining policies use the same Group pass for 140 scores
  and then evaluate 140 additional distinct leaves. Prefer higher
  cosine divided by .07 plus F526's stored value. Take the eight
  best scored leaves from the first pass as seeds. This differs
  from keeping just the last beam of eight. Record the winner at
  that point for a half-price control.
* **Time** walks alternating earlier and later mentions around the
  eight seeds one step per seed per round, predecessor first. Skip
  missing positions and leaves already evaluated. **Shift** moves
  these eight centers halfway around their bank before walking.
* **Event** builds posting lists on up to 48 visible masked context
  IDs at each eligible mention. For each seed select its four
  highest F441 inverse-frequency words present at 2 to 32 distinct
  mentions in the bank. Ignore duplicates and masked names. Take
  one list per seed per round and interleave their entries in time
  order, skipping duplicates. Stop after 140 new comparisons or
  when no postings remain. **Query** starts with up to 32 distinct
  eligible words from the actual question instead of seeds. It can
  choose the postings before seeing any Group result. **Broken**
  reads the words of the eight displaced seeds. All three share
  the same distribution of fallback proposals under a seeded
  random permutation. **Random** uses that permutation alone.
  Limit each walk and charge the raw list entries visited.
* Final selection uses the original question in all cases. Report
  raw cosine ranking over the same proposals too. Compute the full
  bank separately as a diagnostic. Use the same tie rule throughout,
  earliest physical mention wins. Store the exact proposal sets,
  paid scores and ranked finalists. Charge index construction,
  storage and posting reads separately. Equal vector budgets do
  not imply equal latency.

## Decide before evaluating

Primary comparison is Event against each of Wide, Parallel, Query
and Broken. Require at least 12 net additional first-choice group
hits of 384 against **each**, with every lower 95% paired bound
strictly positive. Compare Time with Wide, Parallel and Shift using
the same rule as a secondary test. A missed point target is negative,
a bound miss alone inconclusive. Bootstrap 5,000 times over matched
sets, seed 5321. Also count the target reaching the eight finalists,
each stratum, rescues and spoiled first choices, and how frequently
the correct group was even considered. Fallback uses seed 5322
plus row. These are aligned eight-token address hits. Any reading
claim requires a separate end-to-end check.

Before admission check F528's data bindings and masked indices,
reproduce all original width-eight final lists, prices to 1e-5,
and full-bank corrected first choices. Require 384 complete sets
of eight first-pass seeds. Test a planted link, exchanged seeds,
duplicate postings, both time boundaries, real comparisons and
bounds. After launch reproduce traces and scores in a fresh process
and independently audit all selections, costs, paired decisions
and controls on CPU. Stop on any failure. No training or new exam.
