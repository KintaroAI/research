# F380 · Can similarity tell the reader when to accept a passage?

[F376](../00376-subword-width/README.md)'s width-64 search put
the right record in its four places 1,494 times. Its reader
picked that record 1,264 times, then declined it on 803 of them.
Opening every declined record would also expose many unrelated
stories. Test a cheap acceptance rule. Keep the four candidates,
Price winner, reader and retrieval models fixed. Does similarity
learned by [F370](../00370-subword-offset/README.md) add value
beyond the observed reader costs and initial untrained key?

## Split by stories before learning

* Use only [F360](../00360-subword-longrecall/README.md)'s
  gap-96 open report panel for fitting and calibration. Recreate
  width 64 on its two 24,576-record banks with F370 Random at
  step 4,096. Use the archived passage and query vectors. Price
  its four finalists for the 96 observed subwords with the
  same frozen F258 BF16 reader on the original 4090. No future
  target or future cost enters fitting or calibration.
* Permute the 1,536 F360 questions with seed 3801. Use the
  first 1,024 for fitting and the remaining 512 for threshold
  calibration. Keep each question's source-present and missing
  trials together. Banks stay fixed, so distractors and possible
  records are shared across this split. Fit labels are one
  when the Price winner is the correct source, zero otherwise.
  The only calibration labels used for thresholds identify the
  missing trials.
* Evaluate once on all 3,840 paired F376 questions, the same
  gap and bank size. Use exactly the archived width-64 choices,
  both with and without the true source. F376 is an independent
  panel for estimating the fitted policy, but its earlier results
  inspired this test. Keep shard 48 unused for possible future
  confirmation. Keep the closed exam sealed.

## One winner, different reasons to accept it

Let the Price winner be the candidate with lowest total F258
cost over the observed 96 IDs. Break ties by original retrieval
rank. Use four signals, computed without the true address, any
target, other queries, trial order or information about support.

* **G** is the bits saved by the winner on the last 64 observed
  IDs over their recent prefix alone, as in F376 Guard.
* **P** is the cheapest other candidate's 96-ID cost minus the
  winner's. Also compute **G32**, the savings on the final 32
  IDs, and **P64**, the least last-64 cost of another candidate
  minus the winner's last-64 cost. P64 may be negative.
* **S** is the winner's cosine with the observed query, and **M**
  is S minus the largest cosine of the three alternatives. M may
  be negative. Use F370's FP16 keys with FP64 normalization,
  once at step 4,096 and once at step zero. The zero-step model
  retains F370's frequency prior, architecture and fixed random
  embeddings. It scores **the same four** retrieved records.

| Rule | Inputs | Acceptance |
|---|---|---|
| Guard | G | Original strict G > log₂(24,576) |
| Gain | G | Common calibration procedure |
| Price2 | G, P | Logistic score then calibration |
| Price4 | G, P, G32, P64 | Logistic score then calibration |
| Initial4 | G, P, S, M from step zero | Logistic score then calibration |
| Joint4, primary | G, P, S, M from step 4,096 | Logistic score then calibration |

Price4 and Initial4 match Joint4's four slopes, one intercept
and one threshold. All fitted rules use exactly the same training
trials. Standardize each input by its fitting mean and population
standard deviation. Minimize the summed binary logistic loss plus
half the squared norm of slopes, leaving the intercept unpenalized.
Use double precision with a maximum absolute objective gradient
below 0.000001. No feature selection, resampling or tuning.

**Common calibration.** Accept a score strictly above the
26th largest among 512 calibration trials with missing sources.
This allows at most 25 false openings, about 5%. A 5% exposure
at F376's unconditional wrong-source cost of 0.04425 bits per ID
would cost about 0.0022 bits. Actual selected records may differ.
Evaluate missing-source harm directly. The rate on F376 is free
to change. Report the realized counts and cutoffs for each rule.

For report scoring bind all decisions before loading the F376
continuation losses. Setup checks use a separate fixed replay.
Accepting reuses F376's forced Price read. Declining uses Suffix.
Each cost covers the next 32 subwords with earlier true targets
revealed. Score every trial, including refusals. Charge the same
width-64 search and four-candidate pricing as F376. Report gate
parameters, marginal computations and elapsed fitting and scoring
times. Separate replay of stored costs from full deployment.

## Prerequisites

Authenticate all upstream data, models and code. Check independent
document sets and paired ordering, and disjoint fit and calibration
questions. Verify width-16 retrieval against F370 before increasing
it. Check width-64 query and record key replay, archived choices,
prices, original Guard decisions and continuation costs on the
first 32 F376 trials in shuffled order. Require a 0.02-bit opportunity from Full and Located over
Suffix in both earlier 256-story pilots. Use original Guard as
a known decision. Check the ability to detect correct versus
wrong records, reversed margins, ties, unrelated row changes and
changed targets. Exercise refusal at the exact cutoff, ranking
and decision boundaries. Require at least 100 correct Price winners
in fitting. Stop on failed setup, nonfinite values, unsuccessful
optimization, a degenerate feature, or any stage beyond 30 minutes.

## Decision and diagnosis

On the F376 paired stories, require **Joint4** to meet every
condition below. Any missed point estimate is negative. An
interval miss alone is inconclusive.

1. Lower present cost than Guard, Price4 and Initial4. For each
   difference require positive savings with a positive lower
   95% bound.
2. At least 0.005 bits per ID saved over Suffix when the source
   is present, with a positive lower bound.
3. Excess cost under 0.005 bits per ID over Suffix with no source,
   including its upper bound.

Use 5,000 paired bootstrap samples of the 3,840 F376 questions
with seed 3802. Hold both banks and all fitted rules fixed.
Include Gain and Price2 as descriptive controls. Report true
and false openings, contribution of accepted right and wrong
records, additional correct reads relative to Guard and changes
in missing-source harm. Include discrimination for correct
Price winners and the observed distribution of scores. Separate
the effects of relaxing the cutoff and changing the ordering.
Independently audit scores, margins, model optimum, cutoffs,
deployed choices and outcome intervals on CPU.
