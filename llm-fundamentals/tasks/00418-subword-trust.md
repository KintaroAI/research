# F430 · Can eight slots and the option to refuse improve memory use?

[F425](../00425-subword-indirect/README.md) priced eight retrieved
records under the observed continuation. Whenever the true record
was available, the reader picked it. Yet using the strongest learned
match unconditionally hurt prediction. The median cost gap to the
runner-up was 54.72 bits on correct choices versus 6.10 on errors.
A lexical index found many more records, but missed 41 and 43
learned hits depending on writing date. Test the two ideas separately
on new passages. Does the learned evidence improve an equal-size
lexical list, and can the margin tell us when to trust any list?

## Four banks outside the earlier panel

Use F257's open report stream, frozen F354 Split, F396 Practice,
F411 Pair and F258 on the 4090. No fitting of model weights. Split
on double newlines, dropping tokens containing or spanning a boundary.
Exclude stories touched by any F417 stored IDs or F425 query or future.
Keep one window per remaining story with at least 128 IDs. Use NumPy
default_rng seed 4301, sampling starts uniformly in stream order.
Keep windows whose earlier 64 and next 32 observed IDs have no
common four-ID sequence. Discard questions sharing any 16-ID fragment
with any eligible earlier record. Input inspection gave 5,696 windows
before this last check and 5,690 after it.

With the same generator permute eligible starts and take 4,096. Split
into four banks of 1,024 rows. The first two are for calibration,
the last two for evaluation. Each question asks for its own earlier
64 IDs from the next 32 and then predicts 32 later IDs. Test each
on its own bank and on the other bank in its pair, without telling
the search or the gate whether the true record is present. Use the
other bank only for calibration. Each bank has 512 Split roots at
even rows and 512 Practice roots at odd rows in this random order.
Write once with the selected frozen model. Pair reads each immutable
root once. Freeze all archived bytes. Simulate full index refresh
from those decoded IDs. Use this same readout everywhere except
Recent. Report the equal-date average and outcomes by writing date.
The two dates have distinct random samples here. Other open studies
may have used this stream. Keep the closed exam sealed.

## Same eight reader slots

Score all 1,024 candidates as in F425. Lexical sums inverse document
frequencies over distinct shared IDs containing ASCII letters.
Learned uses the mean projected Pair keys of independently written
16-ID parts and full cosine ranking. Build four lists. Settle index
ties by lower slot and observed-cost ties by earlier retrieval rank.

* **Lexical** takes its top eight.
* **Learned** takes its top eight with refreshed keys.
* **Mixed** takes the first six lexical candidates, then the first
  two unseen candidates from the learned eight. Allocate more slots
  to Lexical given its F425 advantage.
* **Shift** uses the same six and two rule, cycling learned lists
  by one question within each bank before filling the last two.
  This tests whether simply replacing the tail suffices.

For each list use the frozen F258 reader to predict the visible
32 IDs from each preceding 64-ID candidate. Choose the minimum total
bits. Set confidence to the gap in bits between the best and second
best cost. Use the same gate calibration procedure per policy as
[F386](../00386-subword-confirm/README.md)'s absent-source quantile,
with this single score. Take the 103rd highest margin on the 2,048
missing-source calibration cases. Accept only a strictly larger
margin, so at most 102 calibration cases pass. No future word or
correct-address label is used to fit a threshold. Freeze thresholds
before testing. Apply each gate to that policy's chosen record.
Compare with always accepting the same winner. Charge both indexes
when used, even though the reader budget is equal.

Recent reads only the question. Located receives the correct decoded
record by address. Wrong receives the next record in that bank with
wraparound. A refusal uses Recent. Predict the next 32 IDs causally,
revealing earlier true IDs after prediction. Report search coverage,
which correct sources survive selection and refusal, acceptance,
wrong admissions, costs per subword and costs on future positions
absent from the true source. Measure present and missing separately.

## Stop before interpreting a weak setup

Require disjoint story windows, the input counts above, unique source
and query rows, at least 16,000 future positions absent from the
source in each bank, and exact separation of calibration and report.
Pin all checkpoints, writer state and F425 inputs. Replay independent
query projection and causal price controls. Require at least 85%
whole-record read accuracy by date and bank, F411's floor. Check the
actual top eight opportunity of each component against a displaced
address control on source-present banks. Require 10% for Learned
and 40% for Lexical in each bank and date, with displacement below
5%. These are below F425's 23% and 60%. For each bank and date
require Located to save .10 bits over Recent and .20 over Wrong,
versus .28 and .70 in F425. Verify ties, duplicate removal, no
out-of-bank candidates, shifted controls, target isolation and
threshold boundaries. Stop if any prerequisite fails. A changed
setup requires requalification.

## Two registered decisions

Use the 2,048 evaluation stories, 5,000 paired percentile bootstrap
draws, seed 4302. Resample cases within each bank and writing date,
keeping both source conditions and all choices together. Intervals
condition on these fixed banks, thresholds and models.

* **List test.** Relative to gated Lexical, require gated Mixed
  to save at least .005 bits per present target with a positive
  lower 95% bound. Require positive present savings over gated
  Shift with a positive lower bound. Require no more than .005
  extra bits against gated Lexical when missing including its
  upper bound. The saving margin is half F389's deployment floor.
* **Refusal test.** Require gated Mixed to beat always taking Mixed
  in both present and missing cases, with positive lower bounds.
  Also require at least .010 bits saved over Recent when present,
  with a positive lower bound, and at most .005 bits excess when
  missing including the upper bound. These are
  [F389](../00389-subword-streambank/README.md)'s safety and utility
  margins. This is a test of a margin rule on adjacent continuations.

A point miss is negative and a bound miss alone inconclusive.
Report each condition even on failure. Save raw inputs, root bytes,
projections, lists, observed prices, target logits and normalizers.
Replay the arrays in a new process. Verify panel, rankings, choices,
thresholds, costs, intervals and decisions separately on CPU.
Allow 12 minutes per stage and 90 minutes total.
