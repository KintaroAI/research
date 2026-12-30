# F243 · Can a head tell when to search?

[F236](../00236-forest-paths/README.md) recovered distant spellings
with four paths per last-layer head. [F239](../00239-path-fidelity/README.md)
also found better agreement with a full last-layer read at difficult
queries. How much of this benefit can we keep when only a small
share of ordinary head queries may open paths?

## One causal rule

Use both frozen F157 starts in FP32 on one RTX 3090. Run Recent
through layer three. Each head of layer four can keep its Recent
read or reopen exactly four pooled entries as in F236. Follow
the stronger child to the original keys and retain every sibling.

**Peak** uses the largest unweighted logit of a pooled key minus
the log normalizer of the entire Recent read. This puts that key
in competition with recent detail. A mean representing many bytes
has no automatic advantage in the numerator. Calibrate a fixed
threshold at the 90th percentile for each head on the first 16
separate F146 validation passages. Use only queries with pooled
entries. Apply the threshold strictly, without quotas or inspecting
other queries in the same prompt. Include these controls.

* Base and always opening Key4 define both endpoints. Full reads
  every legal key in the last layer as a diagnostic reference.
* Rotate the Peak choices by two heads at the same query. This
  spends the same number of path starts at the same time. Report
  actual splits since depths can differ.
* Compare total pooled mass per head and entropy of the Base
  next-byte distribution with the same calibration. Entropy
  selects every head together. Also try Peak at the 75th and
  95th percentiles as secondary settings.

Keep multiplicity in the softmax. A head without any pooled
keys uses Base. Assemble both possible head outputs once and
select before the output projection. This measures a logical
policy. The evaluation computes all paths and a full-read
reference, so it cannot establish a speedup. The deployed
gate could use pooled scores and normalizers from Recent.

## Decision and controls

Use one position per group of 16 on the 32 F146 report passages
256–287. Pick an offset by group and passage number before reading
labels. Use the same rule on calibration inputs. Omit the last
position if it lacks a target. Measure bits per byte, top-byte
agreement and mean Jensen–Shannon divergence in bits to Full.
Also score all four variants of all 128 F228 scattered far
stories at every byte predicting either spelling. Keep both
preferences strict as in F236. No cue about the answer location,
spelling or gap enters the gate.

On **each** start require Peak to meet all four conditions.

1. Open at most 12.5% of eligible head queries on ordinary text.
   Allow a quarter above nominal for sampling drift.
2. Retain at least 70% of the Key4 increase in paired wins
   over Base, with a positive lower 95% paired bound over Base.
3. Retain at least half of Key4's mean divergence reduction
   against Base on ordinary passages and improve over Rotate
   with a positive lower 95% bound.
4. Cost at most 0.005 extra bits per sampled byte versus Base,
   following F230's ordinary loss margin.

The retention fractions are design targets. Count a nonpositive
always-open improvement as a missed condition. Use 5,000 paired
whole-passage and whole-story bootstrap draws with seed 243.
Report gate usage on names separately. Keep every prompt and
report losses as well as rescues. These development inputs
test a policy on known material.

Before the comparison verify archived F236 scores, source
digests, visibility, changed future and changed current controls,
direct gate calculations and fixed thresholds on separate pilots.
During scoring require both endpoint name scores within 0.001
bits of F236, no discrepancy in wins and equal head counts for
Rotate. Reload and verify with independent CPU reductions within
0.000001. Stop as inconclusive on failed controls or checks,
nonfinite results or any command exceeding ten minutes.
No training or exam.
