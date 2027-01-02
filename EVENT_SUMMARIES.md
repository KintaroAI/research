# What survives in an event summary?

**2 January 2027** · [Design](RECURSIVE_SUMMARIES.md) · [Resume](REUSABLE_PREDICTORS.md#where-to-resume)

The first kind of summary should preserve who gave what to whom. Start with one supplied node containing a transfer. The writer sees no question. For each example change the direction and the order in which the two people are mentioned independently. Require the same answer across paraphrases and the opposite answer for the reversal. Never drop a faithful representation because its search key is poor.

## Confirmed on one aligned event

We stopped after seven studies when [F674](llm-fundamentals/00674-event-confirm/README.md) passed the original success criteria twice on 80 reserved pairs, about 41 minutes into the six-hour allowance. The scope is a single transfer in controlled wording. The refit got 99.92% of triples right at 64 subwords, and 96.93% on short clauses with 12 additional names. [Compare readers](/home/user/data/research/llm-fundamentals/2027-01-02-events/index.html) · [Try different cuts](/home/user/data/research/llm-fundamentals/2027-01-02-events/boundaries.html).

Two small learned heads read the same eight subwords through frozen TinyStories and E5 encoders. Each scores the words for giver, object and recipient. Divide each score by that role’s median training margin and average the two encoders equally. Each block keeps the best word per role and stores its 16-bit ID and half-precision score. Each parent copies the complete record with the higher total score. Ties go left. That is 12 bytes per record, independent of depth, excluding encoders and any additional nodes. This is a learned choice of words with a fixed merge rule.

The leading limitation is the block boundary. When roles fall into separate blocks the writer cannot join them. We kept the original writer for later combinations and tested boundaries in the follow-up below. A learned recursive vector, unstructured prose and search over many stored episodes are still open.

## Overlap from text to summaries

**Follow-up F675–F677** · [Move the windows](/home/user/data/research/llm-fundamentals/2027-01-02-events/overlap.html) · [Inspect duplicates](/home/user/data/research/llm-fundamentals/2027-01-02-events/pairs.html) · [Change sentence length](/home/user/data/research/llm-fundamentals/2027-01-02-events/spacing.html).

Keep the [original F674 reader](llm-fundamentals/dev/event_memory/record.py) frozen. Use overlapping windows by default at each level, with the step size tested independently for each. When two slots are available, take the best two distinct occurrences using the [position-based merger](llm-fundamentals/dev/event_memory/pair_record.py). Reaching the same source through multiple parents does not constitute new evidence. Preserve unrelated repetitions of the same wording. Count the addressing cost separately from the 12-byte contents of each record.

This helps when a local parent needs both events. The best global pair matched a direct scan with the same identity rule. Varying sentence length exposed additional extraction and ranking failures. See [the design](RECURSIVE_SUMMARIES.md#overlap-at-every-level) and the three reports below. The reliability criterion is separate for each length and stream.

## Decision before training

Work from 12:24:49 to 18:24:49 UTC at most, up to twelve focused comparisons. Stop early after confirming a good learned representation on fresh pairs and another seed, with similarity measured separately. Keep all training and evaluation on open inputs. No closed exam.

* At eight subwords require at least 95% complete giver, object and recipient triples on familiar syntax with new actor pairs. Require at least 90% of four-row families perfect there. Require 80% triples **in each** held-out family at eight.
* Require at least 90% familiar triples through 16 and 32. At 64 require 75% triples in each wording family on both practiced and held-out locations, and 60% complete four-row families on the held-out locations. Report individual positions too. Fail a representation that collapses on reversals. Score the learned answer from the stored node alone. A hand-coded grammar rule cannot qualify.
* Treat geometry as another result. Compare the same search head fitted on two noisy copies or on equivalent descriptions with matched reversals. Report where the order of names wins. A search loss leaves a faithful summary eligible for later combination with other types.
* Before a broad claim stress cuts through a clause and more than one event. Compare against exact access and record remaining failures. Synthetic transfer supervision, fixed roles and familiar names bound any claim about meaning.

Begin with the existing recursive F263 writer. Distinguish information lost in writing from difficulty recovering it with a small reader. When a change helps, keep the failed comparison visible. Tests of mixtures, general archive routing and new kinds of summary can follow later.

## [F668](llm-fundamentals/00668-event-roles/README.md) · Separate readout failure from damaged role tokens

At 32 subwords the direct reader solved 6/12,288 transfers at an unseen position. Decoding the same roots with grammar rules solved 12,043. At 64 only 68,868/98,304 decoded triples had all three literal fields intact, even given their locations.

At eight subwords all 12,288 events decoded perfectly. The direct reader solved only 2/3,072 double-object and passive cases.

## [F669](llm-fundamentals/00669-event-geometry/README.md) · Matching equivalent events helps at the leaves

Paraphrase training solved 2,400/3,072 groups at eight subwords versus zero for noisy copies. New verbs passed 768/768. Double-object and passive wording passed 96/768. At 64 only 92/24,576 groups passed and none at withheld locations.

## [F670](llm-fundamentals/00670-event-writer/README.md) · A shared role-trained writer transfers across positions

The shared event writer solved 11,807/12,288 familiar transfers at unseen positions at 64 subwords versus 2 for F668 direct. At those positions it solved 4,061/6,144 new-verb cases and 210/6,144 shifted constructions. Failures began before merging.

## [F671](llm-fundamentals/00671-event-features/README.md) · A matching key can lose the names

At eight pieces, contextual E5 solved 2,717/3,072 shifted constructions against 524 with contextual TinyStories. E5 solved just 478/1,536 “took” cases. At 64, 6,428 quartets passed cosine alone and 42 passed role recovery alone.

## [F672](llm-fundamentals/00672-event-pointer/README.md) · A token pointer preserves identity while role errors remain

A 12-byte E5 pointer solved 90,886/98,304 long transfers. All errors were on “took”. At eight, “took” scored 609/1,536 versus 1,536/1,536 with TinyStories contextual. The latter chose all three words from the transfer in only 40,145/98,304 long cases.

## [F673](llm-fundamentals/00673-event-fusion/README.md) · Keep the three winning words together

Combining two frozen pointers and keeping one clause solved 98,216/98,304 long transfers, gaining 7,330 and losing none against E5. All 88 errors came from 11 repeated “took” cases. The 12-byte message has room for a single event.

## [F674](llm-fundamentals/00674-event-confirm/README.md) · Keep the single-event summary and verify its sources

Both fits passed all 18 checks on 80 reserved pairs. The refitted 12-byte record preserved 81,856/81,920 aligned transfers at 64 subwords versus 75,550 with E5 alone. At shifts 2–5 all 1,105 correct answers borrowed words from unrelated text. One record also discards a second event.

Keeping the two strongest blocks recovered both transfers in 10,224/10,240 examples in either order. That diagnostic scans the leaves and uses twice the storage. We still need to test a recursive two-record version.

## [F675](llm-fundamentals/00675-event-windows/README.md) · Overlap text and summaries separately

Across eight cuts, step two preserved 80,700/81,920 events versus 30,317 with disjoint text. Including sentence ends in 15 windows preserved 81,686 versus 60,578 at regular step four. Step two lost 69 aligned successes. Upper overlap never changed a single maximum. The punctuation control exploits exact eight-piece sentences.

[Inspect the windows](/home/user/data/research/llm-fundamentals/2027-01-02-events/overlap.html). See the [overlap design](RECURSIVE_SUMMARIES.md#overlap-at-every-level).

## [F676](llm-fundamentals/00676-event-duo/README.md) · Distinguish a repeated path from a repeated event

Overlapping local groups preserved 61,362/61,440 handoffs per order versus 51,135 at matched cost. Merging by source positions kept both events on 30,320/30,720 recursive tests. Unkeyed overlap repeated the winner in all 30,720 cases. A word key lost every genuine repeat. The unrestricted scan matched keyed overlap.

[Inspect duplicate paths and repeated events](/home/user/data/research/llm-fundamentals/2027-01-02-events/pairs.html). The local advantage came entirely from geometric coverage.

## [F677](llm-fundamentals/00677-event-spacing/README.md) · Measure competition after overlap restores coverage

At ten pieces, both correct events were proposed in all 13,824 cases. Sentence-guided overlap kept 12,648 pairs versus 5,356 using every window. Only lengths eight and nine met the per-stream floor. At eleven the required span exceeded one leaf. No schedule passed every length.

[Inspect the lengths](/home/user/data/research/llm-fundamentals/2027-01-02-events/spacing.html). At length ten all 1,272 wrong records from the punctuation schedule assigned both people to the same word position. The dense scan also assembled fields across clauses.
