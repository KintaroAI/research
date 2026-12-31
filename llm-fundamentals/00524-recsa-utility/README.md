# F524 · Teach a reader which memories help prediction

**Both the prediction and training-objective tests passed.**
[Plan](../tasks/00512-recsa-utility.md) · [Checks](../tasks/00512-recsa-utility.json)
· [Data](/home/user/data/research/llm-fundamentals/exp_00524/001_utility/verified.json)
· [Inputs](../dev/recsa_utility_data.py) · [Model](../dev/recsa_utility_model.py)
· [Scoring](../dev/recsa_utility_score.py) · [Runner](../dev/recsa_utility.py)
· [Tests](../dev/test_recsa_utility.py) · [CPU audit](../dev/audit524.py)
· Source `bf48ef02` · `exp/00524`

**Learning how a passage affects prediction saved .02432 bits per
subword on 3,840 source-present stories, up from .01876 with Soft.**
The same network trained to identify the correct source chose that
passage slightly more often, 1,240 times against 1,232. It saved
only .02166 bits. Knowing the source and predicting the next words
reward different behavior.

The new model used three predictions. Keeping the recent prediction
and only its preferred older one still saved .02380 bits, at the same
number of language-model positions as Soft. With the source absent,
the three-way mixture helped on average but made **2,499 of 3,840**
stories costlier. There is no per-story guarantee of improvement.

## Primary results

Savings are relative to Recent's 2.41551 bits per future subword.
Positive values mean better predictions. First refers only to the
first target, before the weights incorporate any new observations.
Preferred counts the true record receiving the higher of the two
candidate weights when available. The source was among those two
on 1,283 trials. Equal and Recent make no preference.

| Method | Preferred | Present savings | First | Missing savings | First when missing | Harmed when missing |
|---|---:|---:|---:|---:|---:|---:|
| Recent | — | 0 | 0 | 0 | 0 | 0 |
| Soft | 1,183 | .018757 | .017821 | .002437 | .002566 | 2,616 |
| Equal | — | .016085 | .012740 | −.002818 | −.001953 | 2,507 |
| Identity | 1,240 | .021660 | .022727 | .002873 | .005228 | 2,544 |
| **Utility** | **1,232** | **.024317** | **.027078** | **.004647** | **.009538** | **2,499** |
| Exchange | 51 | .005541 | .000610 | .002534 | .004093 | 2,583 |
| One | 1,232 | .023797 | .027714 | .003158 | .007640 | 2,611 |

Giving the correct source to the reader directly saved .079205 bits.
Utility recovers 30.70% of that opportunity. Utility assigned older
views 38.38% of its initial weight with the source and 27.00%
without. Identity assigned 22.88% and 8.46%. Exchange tests which
candidate benefits from that weight. We have yet to test how much
of the gain comes from increasing the average weight alone.

## Decisions

The balanced score weights present and missing trials equally.
Intervals use 5,000 paired bootstrap draws with seed 5242. Both trials
of a story travel together. Banks and fitted models stay fixed.
The final column is a descriptive repeat with resampling inside
each of the two transfer shards.

| Change in bits per subword | F386 test, 95% interval | F478 transfer, 95% interval |
|---|---:|---:|
| Present advantage over Soft | .005560 [.004771, .006387] | .007137 [.005873, .008547] |
| Balanced advantage over Soft | .003885 [.003328, .004475] | .004776 [.003934, .005706] |
| Balanced advantage over Equal | .007848 [.007175, .008500] | .009336 [.008517, .010145] |
| Missing extra cost vs Recent | −.004647 [−.005710, −.003684] | −.006035 [−.007471, −.004612] |
| Balanced advantage over Identity | .002216 [.001755, .002698] | .003133 [.002469, .003827] |
| Balanced advantage over Exchange | .010445 [.009552, .011350] | .013797 [.012638, .014978] |
| Balanced advantage over One | .001005 [.000709, .001315] | .001484 [.000958, .002075] |

The first four rows passed the primary limits of at least .001
present advantage, positive balanced improvements and missing cost
below .005, with the required bounds. The fifth passed the separate
training-objective test. The last two comparisons are diagnostic.

### A different retrieval method and longer passages

On F478 Recent cost 2.41133 bits and supplying the correct address
saved .109490. Preference counts use the 1,052 questions whose
shortlist included the answer.

| Method | Preferred | Present savings | First | Missing savings | First when missing | Harmed when missing |
|---|---:|---:|---:|---:|---:|---:|
| Soft | 988 | .029623 | .039055 | .003620 | .001975 | 2,211 |
| Equal | — | .027314 | .022870 | −.003191 | −.005469 | 2,035 |
| Identity | 1,030 | .032897 | .044059 | .003633 | .005727 | 2,110 |
| **Utility** | **1,024** | **.036760** | **.048710** | **.006035** | **.010172** | **2,048** |
| Exchange | 28 | .011827 | −.002005 | .003375 | .006902 | 2,115 |
| One | 1,024 | .035207 | .048149 | .004621 | .008310 | 2,192 |

### Outside the name task

On the 118,021 F386 targets outside [F441](../00441-recsa-locate/README.md)'s
404 capitalized IDs, Utility saved .023086 with the source and
.004812 without. Soft saved .017627 and .002546. Across 94,512
such F478 targets Utility saved .035687 and .007387, versus
.028316 and .004267. Even on the 204 and 119 questions with no
flagged word in the query, present savings averaged .020344 and
.054216 for Utility, against .016163 and .045410 for Soft.
This vocabulary screen is imperfect and those subsets are small.

## What each reader sees

We keep the original [F370](../00370-subword-offset/README.md) Random
retriever and [F258](../00258-subword-dense/README.md) language model
frozen. Save an older passage, skip 96 subwords, then show the next 96.
Both candidate passages get a price on these visible words before any
of the 32 target words are released. Each question appears in one bank
with the source and another bank without it. Removing support exchanges
a whole group of passages.

| Role | Stories | Shard | Records per bank | Record length | Correct source in first two |
|---|---:|---|---:|---:|---:|
| Fit on [F376](../00376-subword-width/README.md) | 3,840 | 47 | 24,576 | 64 | 1,260 |
| Test on [F386](../00386-subword-confirm/README.md) | 3,840 | 48 | 24,576 | 64 | 1,283 |
| Transfer to [F478](../00478-subword-lexbank/README.md) | 3,072 | 41 and 45 | 49,152 | 128 | 1,052 |

Fit and test use width 64 in the content tree. Transfer uses RareKeys,
a literal first result and a learned choice from the next 15. It prices
the last 64 IDs in each record, then reads all 128. Search and the final
context length change together here. Across F370 and these three panels,
including pilots and distractors, 154,112 canonical documents were
distinct. We removed the first 256 pilot rows of both collections in
F376 and F386, and checked for exact duplicate pricing records and query
spans across panels. These are reused open tests. Shared shorter phrases
can remain. The closed exam stayed sealed.

### Learn a starting weight for each passage

Each block of 16 visible subwords gives a vector of seven numbers. Include
the candidate's mean and largest cost, the sum and largest saving
against its rival, the sum and largest saving against the last 64
visible words priced from recent text alone, and key cosine. The
two recent comparisons are zero in the first two blocks. Standardize
each feature on fit rows only and clip at eight standard deviations.
The scorer sees no word identity, source address, support indicator,
other test trial or future outcome.

The same network processes each candidate independently. Project
to 16 channels, add six learned position embeddings, run two-head
attention, add its input and average over the six positions. Two
linear layers with GELU between them give one score per candidate.
Softmax these scores together with zero for Recent. Put 75% on this
allocation and another 25% directly on Recent. This bounds extra loss
at two bits per 32-subword continuation when the true prefixes are shared.

* **Identity** learns from which candidate has the correct address.
  When neither does, it learns to favor Recent.
* **Utility** learns by maximizing the probability of the 32 actual
  future subwords marginalized over the three frozen forecasts.
  No source identity enters this objective.

The initial parameters and the 600 batches of 128 trials are identical.
Seed 5241 shuffles all 7,680 fitting trials ten times. AdamW uses a
cosine decay from .003 to .0003, weight decay .01 and gradient norm
clipping at one. Both scorers use terminal weights.

### Score before updating

Freeze the initial weights on both test panels. Each view predicts
the next word. Combine their probabilities using the current weights.
After seeing the true word, multiply each weight by the probability
that view gave the word, normalize and predict the next. Every view
sees the earlier true words. No reader or scorer parameters change.
The experiment measures log scores on given continuations.

* **Recent** predicts from the last 96 visible words alone.
* **Soft** uses the established rule from [F391](../00391-subword-hedge/README.md).
  Only the candidate with the lower total visible cost can contribute.
  It starts at .75 if accepted and .0625 otherwise, with the balance
  on Recent. Use the original decision on every trial.
* **Equal** starts all three views at one third each.
* **Exchange** swaps Utility's two candidate weights, preserving
  the total trust in older context.
* **One** puts that entire trust on Utility's preferred candidate.

### Work and limitations

Each scorer has 1,601 parameters. Both use one seed. We report
logical F258 positions per question, counting both candidate checks
and recent-text pricing where needed. The 920 common positions for
retrieval are two runs of 95 + 127 + 159 plus 63 + 95. The final
prediction uses 127 positions for Recent and 191 or 255 per
older passage, depending on length.

| Method | F386 | F478 |
|---|---:|---:|
| Recent | 127 | 127 |
| Soft or One | 1,238 | 1,302 |
| Utility, Identity, Exchange or Equal | 1,429 | 1,557 |

Utility costs 15.43% and 19.59% more positions than Soft. We priced
both older continuations offline for all policies. These counts
exclude the small scorer, retrieval itself and index construction.
The experiment does not measure latency, free generation or cases
where the desired passage never reached the shortlist separately
from other missing evidence.

## Reproduction and checks

Use the [Makefile](Makefile) with the listed archives under `DATA`
and an unused `OUT`. Use a 4090 for frozen reads and CPU for fitting.
Run `make test preflight`, inspect the [setup checks](../tasks/00512-recsa-utility.json),
then `make run verify`. Both candidate prices and the selected reads
matched for 128 examples per panel before admission. Known-address
savings exceeded .02 on all three. The fit set contained 6,420
examples of neither candidate being correct, 1,009 of the first and
251 of the second. Candidate reversal, suffix damage, matched first
updates, mixture arithmetic and decision boundaries passed.

Both evaluation panels' initial weights were saved before scoring
their 32-subword continuations in the main run. The scorer has no
access to earlier archived outcomes from those panels. We checked
every earlier selected forecast and Soft cost. A fresh process
reproduced the fits and all reads. The CPU audit shares the archive
loader, rebuilds attention from terminal weights with NumPy and
computes each issued probability from cumulative prefix likelihoods.
It matched the priors, costs, resampling and verdicts.

The next test should fit constant weights on the same stories and
preserve the distribution of learned weights while exchanging them
between questions. Compare with a linear rule before spending more
reader positions on larger models.
