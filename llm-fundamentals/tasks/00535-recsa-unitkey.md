# F547 · Does an old memory deserve extra credit when its halves agree?

[F545](../00545-recsa-interaction/README.md) found a large secondary
gain from dividing each folded key by its length before ranking.
When two consecutive directions align, their sum is longer. That
implicitly promotes memories with repeated themes. This can help
or hurt the match to a later question. Is this weighting useful?

## Keep search fixed

On the [F540](../00540-recsa-canopy/README.md) mean tree keep every
internal message and its 1,150 comparisons. Work only on the 192
reached records per question. Use F478's two 49,152-record banks of
3,072 questions each. One includes the source and the other omits
it. Keep frozen F370, the 128-subword record, the 96 skipped IDs,
the 96 visible IDs and the next 32 teacher-forced IDs. No test
answers or eligibility flags affect selection. Resolve ties by
the smaller physical record index.

* **Sum** keeps F538's original half-precision folded keys.
* **Unit** divides them by their norms at write time then stores
  them in FP16. The score at query time is still one dot product.
  Use this quantized variant for primary outcomes.
* **Displaced** multiplies exact unit keys by original lengths from
  the other half of the physical bank, stored in FP16 again.
* **Exact** uses FP64-normalized keys directly as a diagnostic. Apply
  it on Sum's first 16, on all 192 and on the entire bank. Compare
  to an exhaustive search of the original Sum. Measure first,
  first two, first eight and displacement from quantization.
  As in F540 the scan is a diagnostic, charged separately.

## Do the words improve?

Run F524 Utility with each of Sum, Unit and Displaced on both banks.
Freeze the Utility weights, scaling, cosines and reader. Score how
well each candidate predicts the 96 already visible IDs using the
last 64 record IDs. Use Recent plus both full-record forecasts
and update their relative weights only after each next ID arrives.
Compare with the original F524 RareKeys forecast on exactly the same
problems. It uses different search work. It is a reference, not a
matched-cost test. No new training. Reuse identical causal contexts
between policies. Report total positions without that sharing,
projection positions, memory, record length, harm counts and the
fraction of changes due to altered pairs.

Primary is Unit versus Sum. Require at least 100 extra first hits
and 80 extra finalist pairs with positive lower bounds for both,
at least .003 bits per predicted subword extra on present and
.0015 balanced equally across present and missing. Require both
gains to have positive lower 95% limits. Missing-source savings
may decline by at most .001 points, with lower bound above −.002.
Require Unit to beat Displaced by at least 80 first hits and .002
present bits, with positive lower bounds for both. Use 5,000
paired bootstrap draws over whole questions, stratified by source
shard, seed 5471. Report exact address, quantization and prediction
decisions separately. Require at least 99% first-pair agreement
between Unit and Exact over all 192 reached (same ordered pair).
Point misses are negative and interval-only misses inconclusive.
Secondary diagnostics separate evidence from these previously
inspected questions from future confirmation on fresh histories.

Before admission require F538/F540 reached-address and score
identity, F545's restricted cosine replication within two first
hits, F524 RareKeys pricing and forecast reproduction on 128 test
rows and all Recent costs, strict prefix checks after suffix
changes and successful synthetic decision and rescaling controls.
Repeat retrieval and forecasts in a fresh process. Audit the
retrieved candidates, full-bank diagnostic results, priors,
mixture costs, intervals and work on CPU. Use only open data.
