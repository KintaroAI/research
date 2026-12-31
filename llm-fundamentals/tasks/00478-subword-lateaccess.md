# F490 · A second chance after eight predictions

Could a passage that lacked convincing evidence at first earn a
place later? [F483](../00483-subword-silence/README.md)'s Selective
policy protected missing-source stories but kept 89.39% of the
benefit on [F476](../00476-subword-tagtest/README.md). The target
was 90%. With [F488](../00488-subword-pairread/README.md)'s Pair
shortlist at 524,288 records this fell to 76.02%. Distinguish
the cost of missing the first eight predictions from that of
silencing the candidate forever.

## Freeze all retrieval and predictions

Replay the recorded F258 loss on 32 targets following a 32-ID
observation. Use the selected 64-ID record and Recent alone,
with prior probabilities updated from actual earlier outcomes.
Each story occurs with and without its source. Freeze the lookup,
winner, strict cutoffs and all scores. No new fit, tuning or exam.

* Primary immediate panel. Use F476 Rare8 with F483's saved
  reader arrays. All 3,072 stories, four banks and recovered
  records spanning all six writing dates.
* Primary scale transfer. Use F488 Pair at 65,536 and 524,288
  exact records on the same 1,536 F471 questions. Show 1,024
  as reference. F483 calibrated on these missing questions in
  smaller banks with a different readout. Keep this limitation.
* Transfer to omitted text. Replay both [F486](../00486-subword-delayread/README.md)
  panels of 3,072 stories separately, omitting zero, 32 or 96
  wordpieces before the 32 observations. Keep the original
  retrieval only. Confirm F486 verification before using its files.
  These open panels measure a different failure from distractor
  scale. Separate all results and keep paired comparisons within
  a panel. No one panel can rescue a failure on another.

## One prospective second chance

Soft and Silent start the passage at .75 above a 24.3860-bit
lead over runner-up. Otherwise use .0625 and zero respectively.
Recalibrated and Selective do the same with a 37.2937-bit
cutoff. Use F483's full precision for both. **Late** starts
exactly like Selective. Initial approvals follow Selective for
all 32 predictions. For refusals issue the first eight forecasts
from Recent alone, also computing the passage forecast in shadow.
Keep these issued forecasts, even on subsequently approved rows.

After observing all eight outcomes, add the savings in bits
of the shadow passage over Recent on those eight. If this
exceeds log2(15) bits, start a fresh .75 passage and .25 Recent
mixture for positions 9 through 32. Otherwise keep Recent alone.
The threshold is the evidence needed to overcome a .0625
prior in even posterior odds. Approval uses the same .75
starting weight as early grants, a policy choice. Never reuse
the eight outcomes to update the new mixture or change earlier
prices. The score at each step uses only past targets. At most
one passage mixture opens per question, so the two-bit maximum
loss to Recent still applies to each full sequence.

**Rotate** transfers Late's opening decisions at eight between
declined stories, by half the declined count within each origin
bank and condition. Match both work and grant counts exactly.
This is a batched assignment control, never a deployed candidate.
**LateSoft** starts every declined candidate at .0625 after
the same eight Recent-only predictions. Compare it with
Recalibrated to measure the cost of waiting with a low floor.

Charge every policy 760 candidate-ranking positions and 63 for
Recent. Add 127 when forecasting with the passage throughout.
For Late and Rotate, every declined row costs another 103
positions to price the first eight, even on final refusal.
Opening adds the remaining 24 with cached prefix. LateSoft
always adds 127. Report logical positions and fraction over
Selective. This CPU replay establishes no runtime gain.

## Decisions and checks

Report savings against Recent per future subword, survival of
Soft's gain, first and last segment contribution, granted and
wrong counts initially and late, gross penalty across all
stories, number hurt by more than 1e−10 bits and by more than
.1 or one bit over a continuation, and worst excess. Compare
the late donations on true and false winners. Bootstrap whole
questions inside each bank, 5,000 draws with seed 4901. Match
all methods and availability and keep sizes or gaps paired.
Report 2.5th and 97.5th percentile endpoints.

1. **Transfer.** Require positive Soft savings with lower
   endpoint above zero and a mean of at least .010. Otherwise
   relative transfer is inconclusive. Require Late to save
   90% of Soft's present gain, including positive lower
   endpoint for the paired margin. Keep absent permissions,
   early plus late, and harmed fraction at most 3% and
   mean saving at least −.002. Require adverse endpoints
   to clear those guards. Require at most two excess bits
   per sequence allowing 1e−10 for rounding. Judge each
   panel and size separately. The primary joint claim needs
   all three primary comparisons.
2. **Useful late evidence.** Require a positive paired
   mean and lower endpoint over Selective and Rotate with
   the source. Require absent saving within .001 bits of
   Selective including the paired lower endpoint. Judge
   separately from Transfer. A point failure is negative.
   Passing points with unresolved intervals is inconclusive.

Before spending the budget, pin upstream setup and raw archives,
reconstruct winning margins from all eight prices, confirm
Soft and Selective gains, strict cuts, wrong records and missing
controls. On synthetic data test a valuable and a damaging
shadow forecast, perturbations after the eighth outcome, equality
with Recent before grants, matched rotation costs, bounds and
all decisions including bootstrap and reporting. Stop on a failed
prerequisite. Verify by reversed replay, independently reconstruct
the cumulative sequence probabilities and recheck the comparisons
on CPU. Every dataset is open and reused. Do not infer guarantees
on generated histories, other readers or genuinely new domains.
