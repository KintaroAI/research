# Can the workflow improve research judgment?

**Pilot protocol · 27 December 2026.** Compare prediction of recorded outcomes and quality of proposed
experiments separately. This is an evaluation of written research assistance on open historical evidence.
There is no model training. The closed exam stays sealed.

## Before collecting responses

Select 12 past experiments with counted endpoints and documented designs across all four topics.
Authors of the briefs may see the reports. Give only the question, relevant prior evidence, budget,
endpoint and comparison threshold to designers. This is a purposive retrospective sample.
Some thresholds are evaluation yardsticks and differ from the original success criteria.

Give fresh sessions the same blinded cases with arbitrary codes. No browsing, repository access,
other sessions' answers, original plans or results. Use the same word budget and required fields.
Reverse the case order on the second pass for each condition.

- **Plain** receives the common request.
- **Current** also receives the general instructions from the experiment-design skill at
  `ce975b7f`. Omit file navigation and the case-specific example to keep inputs matched.
- **Candidate** adds an explicit reference forecast, a falsification check and a cost constraint.
- **Original** is a synopsis of the historical design used only in the design comparison. Draw it
  from planned procedures. Exclude results. Never impute historical forecasts.

Collect two responses per condition per case. This measures guidance given equal context. It cannot
measure the benefit of searching the repo. The original researchers had more detail than fits in a brief.

## Scoring

1. **Forecast.** Measure absolute error in percentage points on each recorded proportion. Score probability
   of meeting or exceeding the threshold by the Brier score, squared probability error on a 0–1 scale.
   Compare with predicting the threshold as the point estimate and 50% as the probability. Classify
   probabilities of at least 50% as yes. Average individual losses within case, then equally across
   cases. Do not pool denominators or treat repeated responses as independent experiments.
2. **Design.** Two fresh reviewers independently score anonymized plans in different randomized orders.
   Each reviewer sees only briefs, the shared rubric and plan texts. Strip forecasts and rationales.
   Score five dimensions 0–2 each, summed to 10. Average both reviews and both proposed designs per
   condition within each case. Rate the original once per reviewer. Report differences versus original,
   plain and current. Keep per-case wins, ties and losses. Report reviewer agreement.
3. **Decision.** Recommend adopting the candidate only if mean design quality improves by at least
   0.5/10 over current, it wins on at least 8 of 12 cases and both reviewers favor it on average.
   Require no more than 2 points worse absolute forecast error and 0.02 worse Brier score. These are
   practical pilot thresholds chosen before collecting responses. Report whether proposals improve over
   original designs separately. A better design score is a reviewer judgment. Demonstrating a better
   experimental outcome would require executing the proposed changes.

Use paired case resampling for descriptive uncertainty. Examine the largest discrepancies. Do not tune
on these answers and count them as fresh evidence. Preserve the case inputs, response text, ratings,
scoring code, limitations and departures from this protocol.
