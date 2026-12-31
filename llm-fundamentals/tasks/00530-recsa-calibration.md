# F542 · Can recent scores repair an admission threshold?

[F537](../00537-recsa-selective/README.md) admitted 48.8% on a growing
bank and 96.8% on RareKeys. Both the search method and the stories
changed. Separate the two effects by running two selectors on the
same banks in the same order. See whether recalibrating a single
cutoff from unlabelled earlier scores is enough.

## Data and schedule

Use [F478](../00478-subword-lexbank/README.md)'s paired banks as a
historical calibration sample. Reproduce F537 RareKeys scores and
admissions. Derive one median per selector and scorer from both banks
there without reading prices, source labels or answers. Freeze those
six numbers before evaluating a separate open stream. Historical
outcomes have already been studied. Never fit or select on that
population here.

Use F478's drawing procedure on two different TinyStories shards,
data33 and data34. Keep the largest eligible sample in the same
order of preference, 3072, 2560, 2048, 1536. Check disjoint canonical
documents from F370, F376, F386 and F478, the earlier F478 exclusions
and exact training windows. Keep 256 separate pilots. Stop on failed
qualification. No closed exam or updates to model parameters.

The bank contains 49,152 earlier passages of 128 subwords each.
Two banks provide a matched present and missing trial per story by
exchanging a group of records. Sort questions by original document
index within each shard and partition into consecutive independent
128-question streams with cold restarts. Every method and both
banks see the same questions at the same time. Both banks are
available in full from the start. The time axis describes query
arrival, with no changes to the historical bank.

## Information and controls

For each story leave 96 subwords hidden after the passage, supply 96
subwords as a prompt and forecast the next 32. Retrieve two records
with F478 Even or RareKeys. Even searches a balanced tree. RareKeys
takes the first literal match and chooses the other by key similarity
from the next 15. Freeze F537's After, Address and Cosine scores using
only visible text, candidate words and similarities. No availability
or destination index, answer, hidden gap or language model prices.
Record permission before evaluating any continuation.

* Fixed uses F537's fit median for each score.
* Anchor uses the corresponding median from the earlier F478 panel.
* Past starts at Fixed for eight queries, then takes the median of
  the last 64 scores, or all available earlier scores if fewer.
  Admit strictly above this cutoff, then append the score whether
  admitted or declined. Keep separate histories per bank, selector,
  score and stream. Never pool the paired trials.
* Always prices every pair with [F531](../00531-recsa-stream/README.md)'s
  exact Two reader. Recent prices none. Declining uses Recent.
  Compute both forecasts for evaluation. Compare each rule with the
  expected result of a random assignment of the same number of calls
  inside each stream, bank and support condition. These condition
  labels are available only for scoring.

Check the supplied record on all pilots with a minimum .02 bits saved
per subword and lower benefit after a cyclic shuffle. Reproduce F478
selector outputs and F537 calls. Test future damage, cold starts, ties,
updates after refusals, bank isolation, cost and score direction.
Verify in a new process and independently audit on CPU.

## Scoring and decision

Report early (1–32) and late (97–128) along with overall cost and
benefit. Count 127 F258 positions for Recent, plus 730 pricing and
255 old-view positions for each accepted question. Every selective
arm pays search. Report logical work without inferring wall time
from it. Measure bits saved per subword on present, missing and
balanced pairs. Count harmful missing trials by greater total loss
on those 32 answers. Include the magnitude of losses. Bootstrap
5,000 paired draws of whole streams within shard, seed 5421,
preserving both banks, serial dependence and both search methods.
Report 95% percentile intervals. Attribute a substantial fixed call
shift to the selector on these banks if Fixed After admits at least
20 percentage points more on RareKeys than Even with positive
lower bound.

**Primary** is Past After on the new RareKeys streams versus Always.
Require the following conditions.

* Overall and late call fractions each between 45% and 55%.
* At least 85% of present and 80% of balanced savings over Recent
  with lower bounds above 75% and 70% respectively, tested using
  differences. Always must have positive savings in both groups.
* Positive balanced advantage over matched random allocation,
  including its lower bound.
* At least half as many harmful missing trials prevented with a
  positive lower bound on the reduction. Missing mean extra loss
  under .005 bits per subword including its upper bound.

A missed point target is negative. An interval miss alone is
inconclusive. Report the search effect separately. All other
selectors, thresholds and scores are diagnostic.
