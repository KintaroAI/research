# F380 · Can similarity tell the reader when to accept a passage?

**Negative** · [Plan](../tasks/00368-subword-accept.md)
· [Decision rules](../dev/accept_policy.py)
· [Study](../dev/subword_accept.py)
· [Tests](../dev/test_subword_accept.py)
· [CPU check](../dev/audit380.py)
· Source `5a684fe0` · `exp/00380`
· [Verified scores](/home/user/data/research/llm-fundamentals/exp_00380/001_accept/verified.json)

**Calibrating the reader helped. The trained cosine features
did not establish an extra benefit for prediction.** Joint4
accepted 762 correct passages out of 1,264 available Price
winners, up from 461 for the original Guard. Savings over the
recent text alone rose from **0.00700 to 0.01281 bits per new
subword**. The two reader signals alone reached 0.01272.

Using the initial key gave slightly better point savings than
using the trained key. This missed a registered requirement.
The difference is uncertain. Joint4 separated correct from
incorrect choices best overall and opened fewer wrong passages
at its calibrated threshold.

## Keep the passage fixed

At width 64, [F376](../00376-subword-width/README.md) found
the right record among four candidates on 1,494 of 3,840
questions. The reader selected that record 1,264 times but
declined it 803 times. The goal here is to decide when to use
that same selection.

Store 64 subwords from a story. Leave 96 hidden and observe a
further 96. [F370](../00370-subword-offset/README.md)'s Random
model, trained on randomly chosen extra distractors, encodes
the stored records and query into 128-coordinate FP16 keys.
Search a balanced tree of 24,576 records. At each level keep
up to 64 branches. Score all 192 surviving leaves by cosine
and return four candidates.

**Price** uses the frozen [F258](../00258-subword-dense/README.md)
reader to pick the candidate with the least cost over the 96
observed subwords. If a decision rule accepts, put that record
immediately before the recent text. If it declines, keep only
the 96 observed IDs, called **Suffix**. Measure bits per new
subword over 32 targets with earlier true targets revealed.
The reader, shortlist and Price winner are the same in every row.

## Evidence for accepting the Price winner

* **G** measures bits saved on the last 64 observed subwords when
  the winner is included, relative to the recent prefix alone.
  **G32** uses the last 32.
* **P** is the difference between the cheapest alternative and
  the winner over all 96 observed subwords. **P64** compares the
  cheapest alternative on only the last 64 against the same
  original winner. P64 can be negative.
* **S** is the cosine between the winner and the observed query.
  **M** subtracts the highest cosine of the other three records.
  A negative margin means Price chose a different record from
  the retrieval model's first choice. Compute these from the
  original trained keys or an untrained version of the same
  network retaining the subword rarity prior.

| Rule | Evidence | How the rule decides |
|---|---|---|
| Guard | G | Original threshold of log₂(24,576) |
| Gain | G | Calibrate a new threshold |
| Price2 | G and P | Fit logistic score, then calibrate |
| Price4 | G, P, G32, P64 | Fit logistic score, then calibrate |
| Initial4 | G, P, initial S and M | Fit logistic score, then calibrate |
| Joint4 | G, P, learned S and M | Fit logistic score, then calibrate |

Initial4 and Joint4 measure cosine on precisely the four records
returned by the **trained** retriever. Each four-input rule has
one intercept, four slopes and one threshold. Comparing Joint4
with Initial4 isolates how much the learned scores add to the
last decision when the same trained keys already selected the
candidates.

## Registered decision

The primary candidate, Joint4, had to improve prediction over
Guard, Price4 and Initial4 when the source was present. Each
improvement needed a positive lower 95% bound. Only Guard
cleared that condition. Initial4 beat Joint4 on the point
estimate. The difference from Price4 was uncertain.

Joint4 passed both absolute requirements. With the source
present it saved at least 0.005 bits over Suffix with a positive
lower bound. Without it the upper cost bound stayed below 0.005.

| Joint4, bits per new subword | Estimate | Paired 95% interval |
|---|---:|---:|
| Present savings vs Guard | +0.00582 | +0.00438 to +0.00728 |
| Present savings vs Price4 | +0.00037 | −0.00078 to +0.00153 |
| Present savings vs Initial4 | −0.00061 | −0.00168 to +0.00043 |
| Present savings vs Suffix | +0.01281 | +0.01086 to +0.01475 |
| Missing extra cost vs Suffix | −0.00009 | −0.00079 to +0.00057 |

Intervals use 5,000 paired bootstrap resamples of the 3,840
evaluation questions with seed 3802. Banks, models and thresholds
stay fixed. The intervals exclude variation from refitting,
recalibration or changing the banks. Comparisons beyond the
five primary conditions are descriptive.

## What made a difference?

Simply lowering the threshold from 14.585 to 11.475 bits added
144 correct and 63 incorrect openings. It saved 0.00246 bits
over Guard (0.00155 to 0.00339). That accounts for about 42% of
the observed improvement from Guard to Joint4.

Adding the runner-up cost margin with Price2 changed the ordering
of decisions. Compared with Gain it added 223 openings and dropped
40, with another 0.00326 bits saved (0.00200 to 0.00453). Compared
with Guard it saved 0.00572 bits (0.00424 to 0.00720). Adding
trained cosine and its margin to Price2 saved just 0.00010
further bits (−0.00107 to +0.00127).

### Source present

The same 3,840 trials appear in every row. Added and lost count
correct passages relative to Guard. The last two columns split
the total savings over Suffix into contributions from correctly
and incorrectly opened passages, averaged across **all** 3,840
questions. Suffix cost 2.44336 bits per new subword.

| Rule | Open | Right | Wrong | Added | Lost | Cost | Saved | From right | From wrong |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Guard | 516 | 461 | 55 | 0 | 0 | 2.43636 | 0.00700 | +0.00707 | −0.00007 |
| Gain | 723 | 605 | 118 | 144 | 0 | 2.43390 | 0.00946 | +0.00986 | −0.00041 |
| Price2 | 906 | 766 | 140 | 306 | 1 | 2.43064 | 0.01272 | +0.01339 | −0.00067 |
| Price4 | 855 | 742 | 113 | 286 | 5 | 2.43092 | 0.01245 | +0.01305 | −0.00061 |
| Initial4 | 901 | 791 | 110 | 342 | 12 | 2.42993 | 0.01343 | +0.01375 | −0.00032 |
| Joint4 | 849 | 762 | 87 | 334 | 33 | 2.43055 | 0.01281 | +0.01300 | −0.00018 |

### Source missing

The opposite bank holds the same shared distractors and a
different group of 1,920 active records. Every opening reads
a different story. The missing-source limit passed in every
row. Joint4 opened 138 wrong records against 207 for Price2,
saving 0.00099 bits (0.00040 to 0.00163) in these missing
trials. Its advantage over Initial4 here was 0.00089 bits
(0.00035 to 0.00147). Joint4's own cost difference from Suffix
includes zero.

| Rule | Wrong opens | Rate | Cost | Extra vs Suffix | Paired 95% interval |
|---|---:|---:|---:|---:|---:|
| Guard | 82 | 2.14% | 2.44351 | +0.00015 | −0.00043 to +0.00072 |
| Gain | 176 | 4.58% | 2.44418 | +0.00082 | +0.00007 to +0.00157 |
| Price2 | 207 | 5.39% | 2.44427 | +0.00091 | +0.00008 to +0.00172 |
| Price4 | 186 | 4.84% | 2.44407 | +0.00071 | −0.00009 to +0.00149 |
| Initial4 | 192 | 5.00% | 2.44416 | +0.00080 | −0.00003 to +0.00164 |
| Joint4 | 138 | 3.59% | 2.44327 | −0.00009 | −0.00079 to +0.00057 |

## Fitting and calibration

Use [F360](../00360-subword-longrecall/README.md)'s 1,536 open
questions, separate from F376. Each question runs once with the
true record present and once without it. Keep both trials in
the same split. The banks are shared across fitting and calibration.

On 1,024 questions, fit the logistic rules to identify whether
the Price winner is the right source. Use 2,048 trials, including
the missing cases. Standardize each feature by the mean and
population standard deviation across those fitting trials.
Minimize the sum of binary logistic losses plus half the sum
of squared slopes. Keep the intercept unpenalized.

On the other 512 questions, take only the missing trials for
calibration. Set the threshold to the 26th largest score. Accept
a record only if the score strictly exceeds this value. This
allows at most 25 false openings, close to 5%, in calibration.
It leaves the evaluation rate free to change. Keep the original
Guard threshold as a reference. Fitting and calibration have no
access to future text or prediction losses.

There were 338 correct Price winners in fitting, above the floor
of 100. The two prior 256-story pilots showed room for at least
0.02 bits of improvement. With a supplied correct passage, savings
were 0.07485 and 0.08472 bits. With all 256 preceding subwords
they were 0.12676 and 0.12915.

F376 supplied 3,840 evaluation questions, each asked on both
banks. All 27,008 F376 documents, including its pilot, were
separate from F360 and F370 fitting and development documents.
F370's width-16 and F376's width-64 checks repeated the keys and
32 original choices, reader costs and refusals per study. Changing
unrelated rows left each decision input unchanged. Altering
targets preserved the query and stored text. Checks covered
negative margins, ties, equal cutoffs and scoring boundaries.
This is a follow-up on open examples whose earlier results
motivated the comparison. Shard 48 and the closed exam stayed
unused.

## Do the scores recognize the right choice?

Area under the ROC curve (AUC) measures the probability a correct
winner outscores a wrong one, counting ties by half. Across both
banks, Joint4 reached 0.92262. It also led when considering only
trials with the source present. Identifying the source and
reducing future prediction cost are different tests. An accurately
identified passage can still hurt the next prediction.

The table gives the cutoff, false openings on the 512 calibration
questions and AUC on the 7,680 evaluation trials. The last two
columns give the 10th, 50th and 90th percentiles of scores for
correct and wrong Price winners. Guard and Gain use bits. Other
scores are logistic model outputs before applying the sigmoid.

| Rule | Cutoff | Calibration opens | AUC | Present AUC | Right scores | Wrong scores |
|---|---:|---:|---:|---:|---|---|
| Guard | 14.58496 | 11 | 0.88492 | 0.88260 | 0.40, 11.16, 25.11 | −14.93, −2.94, 7.79 |
| Gain | 11.47470 | 25 | 0.88492 | 0.88260 | 0.40, 11.16, 25.11 | −14.93, −2.94, 7.79 |
| Price2 | −0.38691 | 25 | 0.90569 | 0.90584 | −2.24, 0.09, 3.16 | −5.23, −3.08, −0.99 |
| Price4 | −0.28422 | 25 | 0.90743 | 0.90869 | −2.19, 0.15, 3.32 | −5.18, −3.08, −1.02 |
| Initial4 | −0.29384 | 25 | 0.91724 | 0.91805 | −2.23, 0.47, 3.75 | −5.59, −3.38, −1.07 |
| Joint4 | 0.00924 | 25 | 0.92262 | 0.92409 | −2.33, 0.59, 4.10 | −5.93, −3.57, −1.09 |

All calibrated rules spent exactly the same 25 false openings
on F360. On F376 Joint4 was more conservative. The differences
here combine ordering quality and transfer of the fitted cutoff.
One calibration split cannot identify how much of Joint4's
missing-source advantage comes from each.

### Standardized coefficients

The intercept is first. Slopes follow the evidence order defined
above. Each fit took seven Newton updates. The largest absolute
gradient at termination was below 0.000000001. The verified scores
include exact means, standard deviations, coefficients and cutoffs.

| Rule | Intercept | G | P | Third | Fourth |
|---|---:|---:|---:|---:|---:|
| Price2 | −2.5728 | 1.8298 | 0.6435 | — | — |
| Price4 | −2.5696 | 1.4992 | 0.5567 | 0.2519 | 0.3010 |
| Initial4 | −2.7429 | 1.7849 | 0.5716 | 0.6501 | 0.2826 |
| Joint4 | −2.8754 | 1.7046 | 0.5787 | 0.7684 | 0.4828 |

## What would deployment cost?

Every rule starts with F376's [width-64 search](../00376-subword-width/README.md#what-did-the-extra-search-cost)
and its four-candidate Price. That is 1,022 internal vectors
and 192 record vectors per query. Price and the recent reference
together process 1,682 reader positions. A final read takes 191
positions for an opening or 127 for a refusal. With F376's batch
padding, Joint4 would use 13,960,672 reader positions over the
7,680 trials. Guard used 13,936,096. All rules need the same
trained retrieval index and F258 reader.

Price2 uses the already available winner and runner-up costs.
Price4 adds sums over two parts of the observed text. Joint4
needs the already scored four leaf cosines. Initial4 needs a
second key encoder or cached initial keys and fresh query
encodings. Storing another 24,576 passage keys would cost
6,291,456 FP16 bytes per bank. The four-input rules store
four means, four standard deviations, four slopes, an intercept
and a threshold, 112 bytes at FP64 precision.

These measurements cover the comparison itself. The fitting
panel used a new width-64 lookup and new reader pricing. On the
evaluation panel we recomputed features and decisions and replayed
the stored costs of reading or declining. We did not physically
rerun full deployment for each rule.

* Qualification including F360 pricing took 23.28 seconds. The
  main comparison took 11.70 seconds. Fitting and calibrating
  every rule took 12.66 ms.
* For all 7,680 evaluation trials, recomputing the trained
  cosines took 18.81 ms. Encoding initial passage and query
  keys took 51.93 and 13.91 ms, with another 17.89 ms for
  their cosines. Forming the combined feature matrix took
  11.05 ms. Applying each rule afterward took under 0.13 ms.
* Replaying costs and calculating intervals took 2.06 seconds.
  Batched measurements include CPU work and the 4090. They do
  not isolate latency for one query.

## Next test

Keep Price2 as a simple baseline. Before using the remaining
fresh shard, assess whether the learned similarity consistently
reduces wrong openings when the calibration sample changes.
For a practical speed test, compare deciding after one or two
candidate reads with paying for all four. Keep both source
conditions and count actual reader work.

## Reproduce

All 42 synthetic tests passed. Replay reproduced the fit,
calibration thresholds, choices and prediction results. A separate
CPU check reconstructed both key models, search paths, features,
optimality conditions, thresholds and paired outcomes.

Use the [Makefile](Makefile) here, with `DATA` pointing to the
archived fundamentals studies through F376, `CACHE` to the pinned
F257 cache and the original RTX 4090 in PCI bus order.

```sh
export OUT=$(mktemp -d) CUDA_VISIBLE_DEVICES=1
make test preflight
```

Check the [gates](../tasks/00368-subword-accept.json) in
`$OUT/setup.json` before proceeding.

```sh
make run verify
cmp "$OUT/scores.json" "$OUT/verified.json"
```

Verification includes the CPU audit. For the archive's
[tables](/home/user/data/research/llm-fundamentals/exp_00380/recount.log)
and [secondary comparisons](/home/user/data/research/llm-fundamentals/exp_00380/compare-command.log),
export `t` pointing to the directory containing `001_accept`,
`data` to the fundamentals archive and `py` to the study interpreter.
Run `bash "$t/recount.log"` and `bash "$t/compare-command.log"`.
