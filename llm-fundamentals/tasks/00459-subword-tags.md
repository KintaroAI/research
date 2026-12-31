# F471 · Can 16 subwords keep an old passage findable?

[F457](../00457-subword-reindex/README.md) found that a separate
index of letter-bearing subwords beat learned keys for indirect
queries. The postings cost about 118 bytes per passage. Can we
keep the benefit at 32 bytes per record plus a single frozen
rarity table? Can the index still be built if we no longer have
the originals?

## Fixed addresses, two different memories

Reuse F457's verified arrays of 2,048 passages, 1,536 questions,
two banks, six date assignments and frozen G5 readouts for
Bookends and Latest. Bookends is again primary. Latest stresses
migration after measurable reader damage. Use the same 64 stored
subwords, 32 visible and 32 predicted, also testing the other
bank with the source absent. Both banks have 1,024 slots and
768 targets. Preserve all errors. Never update a root or model.
No closed data. This is an open, repeated panel.

For static rarity use the first 65,536 disjoint blocks of 64
subwords in the F257 training stream. Count each vocabulary ID
once per block. Store these counts once in a shared table of
10,000 uint32 entries. Weight token t by
`ln(65537 / (1 + count[t]))`. Only IDs containing an ASCII letter
are eligible. Do not fit thresholds on any new material.

A compact record contains K distinct eligible IDs in uint16
slots. Pad with 65535 when necessary. Count padding as storage.
For each query sum the static weights of shared distinct eligible
IDs in increasing ID order using FP64. Scan all 1,024 records
and keep the eight largest scores, breaking ties by lower address.
Visible query IDs are unrestricted by K.

* **Bank** repeats F457 Lexical with full lists and bank-specific
  rarity. This is the practical reference.
* **All** uses all original IDs with static rarity. It controls
  the change in weighting.
* **Rare8, Rare16, Rare32** keep the rarest eligible IDs at write
  time. Resolve frequency ties by lower ID.
* **First16** keeps the first distinct eligible IDs in text order.
  **Random16** shuffles the ascending list per record, visiting
  all addresses in order with a single NumPy generator, seed
  4711, then takes the first 16.
* **ReadAll, Read8, Read16, Read32** build the same static
  all-ID or rarity lists after migration. Use only the G5-decoded
  text for each date. Every rank sees just the resulting IDs.
  Charge a complete archive decode. Do not repair damaged IDs.
  The original lists are evaluation controls only.

Every method pays for F457's identical F258 read. Select among
eight candidates using only the cost of the observed passage.
Prefer earlier rank on ties. Use F430's frozen lexical cutoff,
even for the sparser lists. Apply F437 Soft with initial weight
75% above the strict cutoff and 6.25% otherwise. Update only
after the true next word. Reuse exact prices only for identical
question and full 64-ID decoded text. Pay for both views and
report actual and nominal work. Record rank coverage, address
selection, exact end-to-end recovery, accepted wrong addresses,
benefit versus Recent with the source, and missing harm including
frequency and worst excess. Report by target date with and
without the source.

## Qualification and stop conditions

Pin F457's verified arrays and parent hashes, reconstruct the
static document counts twice and check identity against the
original bank weights and shifted controls where applicable.
Reproduce all F457 Bank results on both paths before measuring
new lists. Require All coverage above 40% in each bank of
768 queries, and shifted coverage below 5%, before attributing
any loss to sparsity. Shift one address with bank wrap.
Check tie order, padding, tag selection, deterministic random
draws, cross-bank isolation, exact cache identity, causal F258
probabilities, frozen state, mixed reads and decisions. Require
unchanged migrated tags where all subwords are recovered.
Stop on any setup or numerical failure.

## Separate decisions

Keep the two banks separate in 5,000 paired percentile draws
of questions with seed 4712 and carry all assignments together.
Use individual 95% intervals as in F457. They describe these
questions and paths, with no independent training variation.

* **Compact.** On Bookends require Rare16 to offer the correct
  address at least 90% as often as Bank and more often than
  both First16 and Random16. Require present gain positive and
  at least 90% of Bank at every date, with missing costs no
  more than 0.005 bits per subword above Recent at every date.
* **Migration.** Independently compare Read16 to Rare16 on
  Bookends at each date. Require at least 90% of its coverage,
  positive present savings and at least 90% of present savings,
  with the same absolute missing limit. Require Rare16 to save
  over 0.10 bits per subword on each point estimate so retention
  has a meaningful denominator.

Use the adverse endpoint for every condition except the explicit
0.10 point check. Point failures are negative and endpoint-only
misses inconclusive. Include the other budgets and the stressed
Latest results regardless. No speed or absolute compression claim.
Verify all arrays and metrics in a new process, and independently
rebuild the rankings, migration, pricing, paired intervals and
verdicts on CPU. Allow 25 minutes per phase and 65 minutes overall.
