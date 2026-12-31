# F459 · What happens if a retrieval policy runs at every word?

[F452](../00452-recsa-unseen/README.md) tests one position chosen
in advance to need a name. A language model has to decide on its
own whether the next word has anything to do with a name at all.
Does the memory help at the known questions while doing little harm
on ordinary text? Can we constrain what it may change?

## Frozen data and models

Keep F420 Learned, F441's 8,192-step locator and F452's unbounded
search, splice and temperature. Use the first 120 consecutive
non-overlapping 16,385-ID windows of F257 report. At **all** last
128 predictions per window (15,360 total) supply the actual prefix
up to the position and predict the next ID. The last forecast sees
16,384 IDs. The suffix can cross story boundaries. Recompute Recent
and Copy using 1,024 positions apiece and a common 4-row batch.
The locator sees masked names and no ending, next word or target
flag. Form each eligible key once per window as soon as its context
is visible. Exhaustively score the remote set at distance at least
512 and the near set at 56–511 positions. The earliest 24 positions
lack left context. A missing remote candidate means keep Recent.
Compute costs even when the policy could skip a lookup. This is
an accuracy ceiling for exhaustive access only in the sense that
the search exactly maximizes locator score. No speed claim.

For recall, use all 384 F452 paired stories with Lead and Gap at
both lengths. Preserve the archived choice and both exact forecasts.
Every edited target is in the vocabulary subset defined below.
Report errors on real words separately. Avoid counting engineered
names as ordinary language modeling. This is an open panel used for
development, including the data used in earlier F456 diagnostics.

## Variants

* Recent uses the final 1,024 tokens. Copy reads the 49-ID remote
  fragment inserted immediately before the last 32 tokens.
* Relative is F452's probability mixture. Its weight w on Copy
  is sigmoid of (best remote minus best near cosine) divided by .07
  inside the sigmoid. If there is no recent candidate, w is one.
* **Typed** lets the locator change which name is predicted and
  holds everything else fixed. N is F441's entire set of 404
  name-like subword IDs discovered on the training split. Preserve
  Recent's total probability m on N, and every probability outside
  N. Within N mix the two conditional distributions with the same
  w. This gives a proper normalized distribution. The approximate
  lexicon includes false positives and misses some names.
* **Selective** applies Typed only when m is at least .10. Otherwise
  use Recent. This is one potential way to avoid most queries. Count
  realized triggers, including those that predict the wrong type.

Compare ordinary average excess bits over Recent, both inside
and outside N, top ID wins, 99th percentile and maximum positive
loss increase, and count of positions harmed by over two bits.
Report means and paired percentile intervals by resampling the
120 whole windows 5,000 times, PCG64 seed 4591. Also count F452's
strict two-edit wins by panel and wins lost versus Relative.
Publish the counts and differences even if a gate fails.

## Decision

A policy (Relative, Typed or Selective separately) must keep
at least 90% of Recent's intact wins and 90% of Copy's interrupted
wins at **each** length. It must cost at most .002 bits per ID
on ordinary text overall and .05 on actual IDs in N, using the
upper 95% paired bounds as well as the point estimates. Require
Selective also to trigger on at most 15% of ordinary positions,
a count on this stream. The primary claim concerns Typed, others
are diagnostics. A missed point threshold is negative. An interval
miss alone is inconclusive.

Bind earlier data and scores, recover paired scores exactly, verify
alignment, absent candidates, normalization and causality with
changed future tokens, compare rolling candidates and similarities
to independent one-shot extraction, and test decision boundaries.
Stop for failed controls, nonfinite values or timeout. Require fresh
process replay and CPU verification of retrieval, alignment and
policy calculations. No training and no examination of closed data.
