# F531 · Faster evidence for a growing bank

[F524](../00524-recsa-utility/README.md) learned to weight older
passages by their predictive use. [F527](../00527-recsa-assignment/README.md)
found that the amount of trust varies meaningfully across questions.
The candidates were already available. Test these frozen policies
in a changing archive and measure the cost from query to forecast.
Use [F401](../00401-subword-weightupdate/README.md)'s proposal to
price all visible subwords in one causal pass per view.

## Freeze the policies and the evidence

Rebuild [F460](../00460-subword-pageclose/README.md)'s Cap index
as each bank grows through 52, 56, 60 and 64 chunks of 384 records.
Search the current prefix with its original beam. Take the first two
records. Price the last 64 of each on the 96 visible subwords. Use
all 128 per selected record to predict the following 32. Keep the
same F370 keys, F258 predictions, 96-subword hidden gap and two banks.
Observed and future words can never enter the stored records from
their own story. Other stories may share phrases. Test every story at
the first snapshot with its source available, paired with the same
snapshot in the opposite bank. Determine eligibility externally.
The reader only sees the current index and visible text. Use all
1,920 stories again at 64 chunks as a descriptive check. Report
separately the 623 whose whole observations follow the F386 window.

* **Recent** uses only the visible 96. **First** reads the first
  retrieved record directly, without comparing prices or using a
  fallback. These each make a single final pass.
* **Legacy** reproduces the original Soft usage and pricing. It
  takes the cheaper of the two passages and assigns it .75 if
  accepted and .0625 otherwise. The rest goes to Recent.
* **Soft** uses the same decisions but prices both records and the
  reference in three causal passes of length 159, 159 and 95.
  Read 96, 96 and 64 visible target costs, respectively. The old
  implementation processed 920 input positions. The new one uses
  413. Match the old projection blocks where needed.
* **Two** uses the faster pricing and F524's learned weights for
  Recent plus the preferred candidate, assigning all old weight
  to that record. **Three** keeps both passages. **Linear** uses
  F527's affine rule with both passages. Freeze standardization,
  parameters, support floor and candidate features throughout.

Set weights from visible evidence alone. For each view predict using
only the preceding true subwords. After issuing a mixture prediction,
update weights by the likelihood of the newly observed subword.
Reset for each question and avoid any cross-question state.

## Admission and verification

Bind archived source, pricing and fitted weights. Check F376 fit
separation and disjoint continuation windows from F386. Verify the
paired schedule, hidden-word exclusion, query keys and search hits.
Require at least .02 bits per subword for supplying the true record
on the archived set versus Recent. Reproduce the original reference
and candidate prices and Soft decisions on at least 32 trials, then
the original continuation costs. Check the single-pass prices for
exact agreement. Perturb future words to verify causality. Stop on
any failed requirement. Keep these checks on the full result as well.
Recompute predictions in a fresh process. Independently check raw
results, mixture updates, timing arithmetic and decisions on CPU.
No new training, threshold fitting or closed data.

## Timed comparison

Use GPU1 in isolation from other compute jobs. Use one host thread
and F258's 32-row batches. At the full bank sample 512 questions per
bank without replacement, seed 5311. Warm all seven policies first.
Run seven cyclically rotated orders on the same sample. Synchronize
the GPU around each timed call. Include query encoding, search,
transfers, evidence prices, choices, required forecasts and mixture.
Omit irrelevant work for Recent and First. Report building and storing
the index separately. No archive reads, checks or model loading inside
timed calls. Verify that timed forecasts agree with the scored ones.
Report median elapsed time across rounds, range and paired ratios
of complete rounds. This tests batch throughput on the frozen task.
It does not measure free-running generation latency or training cost.

## Decisions

Use balanced savings in bits per future subword versus Recent,
weighting both conditions equally. Pair the two conditions of each
question. Bootstrap whole stories within their original source bank
and first eligible snapshot, 5,000 percentile draws, seed 5312.

* **Forecast** passes if Two beats Soft by at least .001 balanced
  bits with a positive lower 95% bound and costs under .005 extra
  bits versus Recent when the source is missing, including its upper
  bound. **Practical transfer** also requires the median paired
  Two / Soft elapsed time ratio at most 1.10. A point miss is
  negative and an interval miss alone is inconclusive.
* **Pricing** passes separately if Soft reproduces Legacy and its
  median paired total time is at most .90 of Legacy.
* Report other policies, first-subword effect, selected addresses,
  relative work, harmed continuations and subgroup outcomes
  descriptively. Keep paired bootstrap intervals distinct from
  repeated timings on a single machine.
