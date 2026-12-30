# F313 · Remove known training overlaps from the eight-way panel

[F309](../00309-subword-categories/README.md) found **25 of 768** selected
16-ID windows in the F257 training stream. Two of the same 25 also
occurred in F281 passages. The negative result stays on record. Can
the original sampler fill every slot after removing exact matches?

## Frozen selection with one change

Use [F309’s registered rules](../tasks/00297-subword-categories.md)
and unmodified sampler. Keep the same 32 words in eight groups,
fixed preceding-word list, 48 galleries, seed 3091, ordered pairs
and positions 4 and 11. Use the same tokenizer and open data30–32
stories, F268 canonical exclusions and F268 and F278 held documents.
Keep the original byte, word, content, disjointness and masking
checks. Use no model, F310 outputs, semantic inspection to choose
replacements or closed exam.

1. **Round 0** is the archived negative F309 panel. Bind its verified
   record and independently confirm the full list of training hits.
   Start from the union across fields, deduplicated by exact 16-ID
   sequence. Record all 25 starting sequences.
2. Remove **every occurrence** of those sequences from the entire
   eligible pool, regardless of document, marker, position or slot.
   An equal topic, a shared prefix or a different window from the same
   story does not by itself disqualify a candidate. The existing ban
   on repeated canonical stories within the panel remains in force.
3. Rerun the original least-supported-first, hash-priority selection
   on the remaining pool. Recompute support. All slots can change
   because they compete for documents and compatible contexts.
4. For every new panel rescan all possible 16-ID starts in F257
   training and in all F281 passages, continuations, synopses and
   passage-to-continuation joins. Include starts spanning scanner
   chunks. Never join unrelated F281 rows. Stop at the **first**
   panel with no matches. Otherwise add its newly observed exact
   sequences to the permanent exclusion set and repeat, allowing
   at most six further rounds after the first replacement, seven
   replacement panels total. No seed changes or extra attempts.

## Verification and decision

Retain each attempted panel and a ledger covering round 0 onward.
For each round record the panel digest, per-source start counts and
hit indices, the exact sequences found and the cumulative exclusions.
Indices are zero-based in gallery, side, category order. Save the
final panel and human-readable review in the F309 format. Report the
number of windows and canonical documents shared with F309.

Require all F309 layout, vocabulary, byte, document and balance
checks again, 768 distinct canonical stories and 768 distinct
neutral windows, no shared content stems between sides of any
gallery, deterministic regeneration and **zero** final training
matches. An independent CPU audit recounts the hits for every
round and rechecks original source windows and the exclusion
history. Include synthetic controls for a copied sequence across
documents, a nearby nonmatch, accumulated bans and the stopping
rule. Cap each command at 35 minutes.

A failed prerequisite, infeasible assignment, exhausted round
budget with residual matches or audit discrepancy blocks F310.
No model scoring belongs in this study. Passing certifies exact
16-ID separation from the checked streams. Shorter phrases and
familiar word associations can still recur. This filtered
open panel reuses the original F309 sampling design.
