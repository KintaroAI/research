# F437 · Will the same four rules transfer without calibration?

[F436](../00436-subword-backoff/README.md) tested three changes on
already scored [F430](../00430-subword-trust/README.md) stories.
Strict retained 94.50% to 94.57% of useful savings. Fixed and Soft
kept more of that benefit. Fixed had better average missing results
than Soft. Soft limited the worst additional cost to two bits.
These conclusions share F430's original evaluation stories. Check
which survive on unused stories with no further calibration.

## Fresh panel and unchanged rules

Use F257's open TinyStories data and the exact F430 eligibility rules.
Of 5,690 qualifying stories, F430 used 4,096 for calibration and
evaluation. Take the next 1,536 entries of that same permutation.
Keep the remaining 58 unused. These stories were eligible for F430
but never scored in that experiment. Earlier unrelated studies
may have used the same open stream. Keep the closed exam sealed.

Retain two 1,024-record banks. Fill the additional 256 slots in
each with distractors from shorter stories. Exclude all stories
touching F417 records or F425 eligible windows as before. There
are 604 such shorter stories of 64 through 127 IDs available.
Use the first 64 IDs. Require unique rows across the new banks
and exclude short sources sharing any 16-ID sequence with any
of the new questions. Draw the needed 512 without replacement
with seed 4371, then shuffle pairs of adjacent rows together
within each bank. The first 768 eligible stories enter bank
zero, the other 768 enter bank one. Independent pair shuffling
prevents a preference for eligible rows in ties and keeps
exactly half in each writing date.

F354 Split writes even slots and F396 Practice writes odd ones.
F411 Pair reads each root, with frozen weights and wire bytes.
Build current keys from decoded IDs as in F430. A query gets
32 subwords adjacent to its 64 earlier ones. Use Lexical or
Mixed as in F430, the latter using six lexical suggestions
then two new learned suggestions. F258 prices all eight
candidates using the observed 32 IDs and keeps the cheapest.
Use the gap to second place and F436's **frozen** thresholds.

* Hard uses the retrieved passage if accepted at F430's 5%
  calibration setting. Otherwise it uses Recent.
* Strict uses F436's 1% setting with the same fallback.
* Fixed keeps 75% probability weight on the retrieved passage
  if accepted by Hard, 6.25% if declined. Recent takes the rest.
* Soft starts from the Fixed weights and updates after each
  observed answer by multiplying by the assigned likelihood
  and normalizing. Reset between cases.

Predict the 32 future subwords from each query in the bank
with the source and in the bank lacking it. Reveal the true
answer after each prediction. No addresses, source condition,
dates or future targets enter selection. Count 8 times 95 reader
positions to select, 127 to read with the retrieved passage
and 63 for Recent. Charge both on every mixture. Mixed still
uses two searches. Do not fit models or alter thresholds.

## Prerequisites

Pin upstream data, code and model checkpoints including F436
cutoffs. Verify the disjoint panel, short distractors and pairing
counts. Require at least 12,000 future positions in each bank
whose ID does not appear in their stored source. Check every
bank and writing date. As in F430, require at least 85% exact
archive reads including distractors and separately on eligible
passages. On eligible cases require at least 40% Lexical and
10% Learned coverage among eight. Displacing the target by one
slot must produce less than 5% hits. The true decoded address
must save at least 0.10 bits per subword over Recent and 0.20
over a neighboring wrong record. Verify query isolation, causal
prices and updates, the Hard and Strict thresholds, tie behavior,
mixture weights, read counts, loss bounds and policy decisions.
Stop if any prerequisite fails. The actual performance of Hard
is an outcome here. Do not filter which stories enter evaluation
using Hard's savings or costs.

## Same decision and two diagnostics

Require the same three conditions as F436 for each alternative on
**both** indexes, separately. Against Recent, preserve at least
90% of Hard's present savings, have no more than 0.005 extra bits
per subword when the source is missing, and save strictly more than
Hard under that condition. Require all point and adverse 95%
interval endpoints. Record a point miss as negative, a bound-only
miss as inconclusive. Use 5,000 paired bootstrap draws within
bank and date with seed 4372. Condition on these fixed banks,
thresholds and models.

Check separately whether Soft still beats Fixed on present averages
and whether Fixed still beats Soft on missing averages. Give
intervals and avoid interpreting an overlap with zero as a clear
ordering. Report shares of harm, gross positive harm, worst
additional bits per question and counts over two bits, average
initial and last weights, results by date and positions as in F436.

Archive arrays including winners, gate decisions and per-target
costs and weights. Require a fresh replay. Separately reconstruct
the input panel, lists, gates, pricing, mixture trajectories,
intervals and decisions on CPU. Allow 12 minutes per stage and
90 minutes including documentation.
