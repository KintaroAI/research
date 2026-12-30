# F425 · Can a later passage find the earlier memory after learning?

[F417](../00417-subword-vintages/README.md) rescued the older date
by rebuilding its keys. [F422](../00422-subword-openquota/README.md)
showed why literal quotations give a weak test of useful memory.
Keep the same roots and ask different questions. Can the next
part of the story locate the earlier one? Does that help predict
subsequent words? [F365](../00365-subword-prekeys/README.md) warns
that averaged neighbor keys may fail even before introducing drift.

## Inputs and frozen weights

Use all 2,048 F417 records as candidates, in their original banks
of 1,024, with the two F417 mixed-date assignments. The immutable
roots were written by F354 Split or F396 Practice. Use each of their
fixed 64-ID Pair reads, even if imperfect. Neither date nor address
of the wanted record is supplied at search time. No training or
closed data. Use an RTX 4090 to compute the new queries and prices.

Take the next 32 adjacent subwords as the query and the following
32 as future targets. Restrict scoring to windows with no double
newline in the 128 IDs and no common contiguous four-ID sequence
between the earlier 64 and the query. Inspecting the open inputs
gives 531 rows, 262 and 269 in the two banks. No 16-ID query
fragment occurs in any source record in its bank. Keep the same
candidates even if they cross story boundaries. Both assignments
give the same questions and targets, scored once per writing date.
Repeated individual words, short phrases and natural continuation
cues remain available.

## Four searches, one common reader

The Pair writer independently embeds two 16-ID pieces using
[F406](../00406-subword-keydrift/README.md)'s batch arithmetic.
Average the two 128-dimensional FP16 projected keys in FP64,
then normalize. Each saved record key similarly averages its four
components. Search every candidate by FP64 cosine, except in
the lexical condition. Settle ties by lower slot. Keep eight.

* **Saved** uses the keys at the writing date.
* **Refresh** uses F417's current keys computed only from the
  Pair reader's decoded roots. The roots stay unchanged.
* **Fresh** uses the current Pair key from actual original text.
  This same-version index is a reference for the opportunity
  available to this particular representation. A fresh key can
  still miss the answer.
* **Lexical** uses binary sets of IDs containing an ASCII letter.
  Sum ln(1025 / (1 + document count)) over the distinct shared
  IDs in the query and Pair's decoded record. Count documents only
  in the corresponding mixed bank. This baseline uses the same
  decoded IDs as Refresh, with no need to re-encode them.

Report first, top eight, selected address, and joint success
requiring the selected address and all 64 earlier IDs read correctly.
Use the frozen F258 Transformer to price the 32 observed IDs with
each of the eight decoded candidates prepended. Choose the lowest
total cost, breaking ties by earlier retrieval rank. Only after
choosing evaluate the 32 future targets by causal next-subword
loss in bits with earlier real tokens visible. Use the same
unmodified readout even for Fresh. Compare Recent (query only),
Located (true address supplied) and Wrong (address shifted by one
within its bank). Separately report future costs on the 8,495 ID
positions absent from the entire earlier source. Include workload.

## Admission and outcome

Check source hashes, all candidate identities, dates, eligibility,
no exact quote and isolated projection. Match archived Pair child
keys on 2,048 source excerpts with minimum cosine 0.995 and mean
above 0.9999, allowing cross-GPU BF16 differences. Check changing
a query neighbor leaves the other piece fixed. Check frozen state,
known ranks, ties, lexical counting, pricing, causal target masking
and decision boundaries.

Use only controls before admission. Require Fresh top eight at
least three times random (8/1,024) overall and twice random in each
bank, above the cyclically displaced winners by at least one point.
This low floor reflects F365's 4.49% top four on adjacent open
passages with a much larger bank and overlapping phrases allowed.
Also require Located to save at least .01 bits per target over
Recent and .02 over Wrong on each date. F365 found about .07
bits of opportunity with a longer query. Stop on any failed gate.
Requalify a changed setup. No results from Saved, Refresh or
Lexical are needed for these checks.

**Primary** asks whether refreshing the search index restores
access on this indirect task. Require a positive original-date
top-eight gain over Saved, with a positive lower paired 95% bound.
Require Refresh to remain within two percentage points of Fresh
on both dates including the lower bounds above minus two, F417's
tolerance. **Secondary** asks whether using the selected Refresh
record actually helps. Require positive mean savings over Recent
and Lexical with positive lower bounds on the equal-date average.
A point miss is negative and an interval miss alone is inconclusive.
Record both outcomes. Keep lexical advantages, novel-ID costs and
individual date scores separate.

Use 5,000 paired percentile bootstrap draws of eligible rows within
each bank, seed 4251. Keep both dates, 32 targets and conditions
together. The banks and checkpoints are fixed. Save projected
queries, ranks, observed costs, future target logits and normalizers.
Replay in a fresh process. Verify lists, selection, losses, rates,
intervals and decisions with a separate CPU recount. Allow 12
minutes per stage and up to 75 minutes overall.
