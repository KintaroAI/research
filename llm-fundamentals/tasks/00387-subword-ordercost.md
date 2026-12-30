# F399 · Can ordering eight pieces help predict the next words?

[F390](../00390-subword-reassemble/README.md) sorts eight fragments
from [F386](../00386-subword-confirm/README.md) stories. A nearly
correct ordering can still restore useful context. How much of
the continuation gain survives, and how much comes just from
choosing the final piece?

## Freeze the reader and every order

Wait for verified F390. Use only its saved **Touch** choices and
the 3,840 F386 report stories behind them. Confirm each piece against
F386 IDs [80,208) split into eight groups of 16, in F390 presentation
order. Do not access its gapped orders. Use every report row, including
ties, repeats and poor forecasts. Keep the first 256 F386 stories
separate for qualification.

The reader [F258](../00258-subword-dense/README.md) sees exact source
IDs in the chosen order. This isolates ordering and assumes an exact
text store. No decoded approximation, ranks, roles or separators enter
the reader. Orders come from the stored tree forecasts alone. No target
or new language model score informs any order. Bind all inputs and
orders before scoring 32 subsequent IDs at [208,240), giving only
earlier true targets when predicting each one. Use F386's frozen BF16
scoring path on GPU 1 (4090), batch 32. No fitting or model selection.

* **Shuffle** keeps the F390 presentation. **True** restores all 128
  subwords in source order. **Latest** uses only the final true 16.
  **TrueLast** moves the final true piece to the end, leaving the
  other seven in presentation order.
* **Child** is primary. Read the eight pieces as F390 ordered them
  with F373's 16-only continuation. Repeat for **Low** (two-level
  model's child links) and **Together** (combined child and parent
  links). For each, **Last** moves only its predicted final piece
  to the end of Shuffle, preserving the other seven in presentation
  order. **Only** reads just its predicted final piece.
* Measure mean bits per target subword, first, next seven and final
  24 subwords separately. For each predicted order decompose its
  reduction versus Shuffle into moving the last piece, then ordering
  the other seven with that same last piece. Compare Last with Only
  to quantify the value of the seven shuffled pieces. Report true
  last-slot accuracy and performance when it is right and wrong.
  Report exact vs inexact orders too. Give counts and suppress
  conditional means for fewer than 100 stories. These are descriptive
  slices. A gain within one slice need not be caused by that property.

## Checks

Verify source hashes, distinct stories, the eight-way shuffles and all
three F390 path summaries against the saved decisions. Use exact
reassembly, displaced and degenerate path fixtures, last-slot invariance
and role-free controls. Confirm that changes after 207 cannot affect
any chosen prefix, and first-target predictions ignore later targets.
Reproduce 32 archived Full and Suffix rows from F386 as a separate
reader check with those scores barred from prefix selection. Require
True to save at least 0.02 bits per target against Shuffle on the 256
pilot stories. Freeze the model, replay every cost and independently
check all orders, raw inputs, counts, costs and paired intervals on CPU.
Stop on failed setup, nonfinite scores, parameter changes or replay
mismatch. Allow 15 minutes per stage, within 45 minutes overall.
Use open studies only. Keep the closed exam sealed.

## Decision

Let T be Shuffle cost minus True cost and C be Shuffle cost minus
Child cost. Require C at least **0.010 bits per subword**, C at least
**25% of T**, and positive paired lower 95% bounds for C and C − 0.25T.
If the report T is below 0.02, treat the opportunity as inconclusive
and avoid recovery fractions. Otherwise a point miss is negative and
a bound miss alone inconclusive. True gives a reference value that another ordering may exceed.

Separately, ask if Child improves over ChildLast by at least **0.003**
bits with a positive lower bound. This addresses earlier ordering
given the same final piece at equal prefix length. Include paired
differences against Latest and TrueLast, and Low and Together against
Child and each other as diagnostics. Use 5,000 draws of complete
stories with replacement, NumPy PCG64 seed 3991 and percentile bounds,
keeping all methods and positions paired. This study reuses open stories
and a single frozen reader. It cannot establish generation quality,
causal understanding, or fast indexing. F390 exhaustively scored
40,320 permutations per story.
