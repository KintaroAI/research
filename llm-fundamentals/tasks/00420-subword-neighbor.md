# F432 · When should a search check the passage before each match?

[F416](../00416-subword-twotrees/README.md) found that splitting
search across similarity and time cost more true sources than it
added. Randomly interleaved stories gave little chronological signal.
In [F421](../00421-subword-timeread/README.md) reading two actual
predecessors instead of unrelated records gained 66 older name wins.
The second time tree added just three. Here ask whether **using a
predecessor during search** improves ordinary text prediction when
each record really has a chronological neighbor.

## Panel and controls

Reuse the 3,840 open TinyStories windows, two bank assignments and
query permutations from [F386](../00386-subword-confirm/README.md).
Each story contributes a 96-subword query and the following 32 targets.
Place one earlier 128-ID record in exactly one of the banks. End that
record either 0 or 32 subwords before the query, in independent replays
of every story. Preserve all 22,656 distractor stories in each bank.
Extend each filler to 128 contiguous subwords around its original
64, reaching 64 earlier if possible and otherwise taking the earliest
128 interior IDs. Check against the original document. The bank always
contains 24,576 real passages. Keep the same 128-ID records available
to **every** reader. Address order, bank identity, gap, source presence,
trial number, future words and story identity cannot inform the choice.

Use the separate open [F376](../00376-subword-width/README.md) panel
with the same procedure for calibration and setup. No fitting on the
measured panel. This reuses familiar stories with a different task.
Use frozen F370 Random at update 4,096, F258 Dense and F386 Two.
No new training. No closed exam access.

## One index and a choice of how to spend 96 comparisons

Call the last 64 subwords of a stored record its anchor. Build just
one [F426](../00426-subword-indexbatch/README.md) five-projection
similarity tree on the anchors. For each visible query search down
the tree at width 64, scoring 1,022 child summaries. Open the 32
highest scoring leaf groups first, scoring 96 anchors individually.
Use the difference between the two largest anchor cosines as the
confidence signal. Fit one median on **all 15,360 F376 queries**
across both gaps and banks, without prices, labels or outcomes.

* **Wide** scores 96 new anchors in the remaining 32 groups.
  Take the best two of all 192 anchors by cosine.
* **Back** instead scores the preceding 64-subword keys of those
  first 96 anchors using the same query. Rank by the sum of the
  two cosines, keeping two. No new candidates.
* **Adaptive** uses Back if the gap between the best two anchors
  is below the frozen median. Otherwise use Wide. Compute only
  the chosen search path per question. Record real elapsed time.
* **Broken** uses exactly the same switch but takes the preceding
  keys from the next physical slot, wrapping at the end of the
  independently shuffled bank. The reader still receives intact
  text. This checks whether chronology adds more than a score
  perturbation. Draw no alternate layouts after seeing results.
* **Random** is the expected result of randomly reassigning the
  same number of Back slots among all questions within each bank
  and replay. Compute analytically from the Wide and Back trials.
  This is a control for the rate of using Back, never a deployed
  switch. Report its expected quality separately from timings.

Break ties by physical address. Every search scores 1,214 vectors.
Back, Adaptive and Broken need one extra 128-coordinate FP16 key
per record. Report bank bytes including full text, layouts, keys
and summaries, build cost including both encodings and query work,
routing, number of prices and total elapsed time. Also report the
share of Adaptive queries routed both ways. Keep the extra key cost
visible alongside Wide, which needs no predecessor keys.

## Measure the next 32 predictions

Use the original F386 prices on the two finalists' anchors only.
Choose and accept using the 96 visible subwords. Commit every
decision before showing the continuation. Give the reader all
128 stored IDs from the chosen passage followed by the query.
Use [F395](../00395-subword-streammix/README.md)'s Soft mixture
with the 96-ID recent view, starting at 75% for accepted matches,
6.25% otherwise. Update the weights only after each true subword.
Every method pays for two prices and their references, 920 logical
positions, and both final views, 255 and 127 positions.

Measure bits saved relative to the same reader on the query alone.
Report the same reader with the true 128 IDs supplied, a privileged
reference. Count true records among finalists and chosen records
as diagnostics. Show gains and losses relative to Wide, separately
by interruption, switch, and source presence. Include a diagnostic
ceiling based on the better of Wide and Back **after** the result,
which cannot be used for prediction.

## Decision and limits

Primary success requires Adaptive to improve present savings over
Wide by at least .001 bits per ID, clear both Back and the analytic
Random by more than zero, and beat Broken. Require positive lower
bounds for all four differences, and a positive gain over Recent
itself. Require both missing-source savings over Recent and the
missing-source advantage against Wide to exceed −.001, including
lower bounds. These are F416's material benefit and harm margins.
A positive average when the source is missing could reflect
helpful unrelated text. It cannot demonstrate faithful retrieval.

Secondary test Back alone against Wide. Require .001 bits or more
present improvement, positive savings over Recent and the same two
missing-source guards with the same lower bounds. For either test
a point miss is negative. An interval miss alone is inconclusive.
Use 5,000 paired whole-story percentile bootstrap draws with seed
4321, keeping both sources, gaps and policies together and treating
the observed Random allocation rates as fixed. No sweeping cutoffs.
The two banks and the single calibration remain fixed.

## Before scoring

* Pin both source archives, weights and dependencies. Reconstruct
  original fillers, distinct canonical documents and the two gaps
  for each panel. Verify no active anchor occurs in a missing bank.
  Require 3,840 paired questions at every interruption in each panel.
* Use separated synthetic cases to check both directions of the
  allocation trade, ties and a damaged predecessor. Verify exact
  budget and all first 96 scores against an independent ordering.
  Compare full Wide rankings with F416 search on the same layout.
  On real keys, verify that exhaustive expansion recovers the exact
  four nearest and key identity. Check the switch on calibration
  only. Require at least a quarter of the pilot cases in each branch
  for each gap. Verify no overlap of calibration and measured stories.
* On the separate 256 F386 pilot stories, reproduce the F389 recent
  cost. At each gap require that supplying the true 128 IDs beats
  both the recent view and rotating the true sources by at least
  .02 bits per ID. Damage later targets and check the first prediction
  and initial mixture weight are unchanged. Check verdicts, equal-rate
  expectations and costs on known examples.
* In a fresh process require exact records, placements, rankings,
  prices, final probabilities and decisions. Independently audit
  on CPU the routing, confidence, prices, mixture arithmetic,
  membership, diagnostics and intervals. Stop on failed setup,
  omitted trials, nonfinite results, mismatch or timeout.

This is external retrieval in open stories. A positive result
would not establish a faster attention kernel, semantic reasoning
or transfer to another domain.
