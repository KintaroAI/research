# F483 · Skipping unconvincing memories almost kept enough benefit

**Transfer missed the point target. Assignment passed.**
[Plan](../tasks/00471-subword-silence.md) · [Checks](../tasks/00471-subword-silence.json)
· [Runner](../dev/subword_silence.py) · [Rules](../dev/silence_rule.py)
· [Tests](../dev/test_subword_silence.py) · [Audit](../dev/audit483.py)
· Source `00f8fdcf` · `exp/00483`

When the right passage was missing, the number of questions
that got worse fell from **2,654 to 25 out of 3,072**.
When it was present, the selective reader kept **89.39%** of
the original prediction gain. We required 90%. The measured
shortfall was small and its direction uncertain. The worst
loss for a full continuation remained two bits.

## One decision before predicting the continuation

Keep the [F476](../00476-subword-tagtest/README.md) Rare8 lists
and F258 scores. Given a stored passage, how well does the reader
predict the 32 already observed wordpieces? Take the lowest
total cost of the eight, and compare its lead over the next
best candidate with a cutoff. The inherited cutoff was 24.3860
bits. To get the new cutoff, take only the 1,536 missing-source
questions from [F471](../00471-subword-tags/README.md). Keep
the biggest lead for each across six writing schedules. Set
the cutoff at the sixteenth largest value, 37.2937 bits. Only
15 calibration questions exceeded it.

Predict 32 subsequent wordpieces one at a time, usually giving
the retrieved view .75 initial weight on acceptance. Update both
weights using each realized wordpiece after predicting it. A zero
weight stays zero. Hard uses a single view for the continuation.
Reversed rotates Selective permissions by 384 questions within
each bank, maintaining exactly the same number of positions.

| Policy | Cutoff | Weight if refused | Present gain | Missing gain | Wrong high if missing | Missing harmed | Worst missing loss |
|---|---|---:|---:|---:|---:|---:|---:|
| Soft | Inherited | .0625 | .17065 | −.00019 | 201 | 2,654 | 2.00 |
| Silent | Inherited | 0 | .16756 | −.00169 | 201 | 160 | 2.00 |
| Recalibrated | New | .0625 | .16690 | +.00140 | 31 | 2,654 | 2.00 |
| **Selective** | New | 0 | .15255 | −.00031 | 31 | 25 | 2.00 |
| Hard | New | 0 | .15581 | −.00166 | 31 | 25 | 20.41 |
| Reversed | Rotated | 0 | .09198 | −.00035 | 31 | 26 | 2.00 |

Mean gains are bits saved per subword against the recent-only
prediction. Worst loss covers all 32 positions. Retaining .25
probability for the entire recent-only sequence limits the penalty
to two bits. This argument requires both views to condition on
the same earlier answers. It gives no guarantee for generated text.

## What changed?

Selective gained .15255 [.14501, .16045] bits per subword
with the source present. It missed 90% of Soft by .00104
[−.00216, .00434] bits. The gain over Reversed was .06057
[.05404, .06733]. Of its 1,777 accepted records, nine were
wrong. Those nine cost .00023 bits per wordpiece on average
against Recent. Using Hard cost .27796 on the same nine.

With the source missing, 1.01% [.68%, 1.37%] passed the new
cutoff, below 3%. Those 31 cost .03080 bits per wordpiece
on average. The penalty across all questions was .00031
[.00006, .00054], under .002. Only .81% of the questions
were harmed. Tightening the cutoff alone kept 97.80% of
the gain and reduced high permissions. It left thousands
of small losses in place. Among absent questions Selective
required 2,532,193 scoring positions against 2,918,400, a
13.2% reduction including ranking. The counts estimate the
work to issue those forecasts from scratch. This experiment
replayed saved costs.

The correct record reached the eight and won 1,969 times.
Using just the first 16 visible costs changed 344 selections
and kept 1,967 true records. The last 16 changed 939 and
kept 1,719. On missing questions 957 and 1,856 changed.
The last half still conditions on the first and the candidate
list still uses all 32. This comparison motivates testing
delayed questions with the intervening text actually removed.

## Checks

Intervals resample 5,000 sets of complete questions inside the
four banks, seed 4831. One open evaluation panel, reused after
its overall results informed the question. No tuning of the
cutoff on that panel. [Makefile](Makefile) uses only F471 and
F476 with a fresh OUT. Run `make test preflight`, inspect, then
`make run verify`. The two panels have disjoint visible questions.
All baseline choices and gains matched. Fresh replay and a
separate CPU calculation of cumulative probability ratios verified
the decisions, costs, updates and bounds. Both development suites
passed. Files in `~/data/research/llm-fundamentals/exp_00483/001_silence/`.
