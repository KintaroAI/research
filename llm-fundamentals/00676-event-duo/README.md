# F676 · When do overlapping parents keep two events together?

**Verified** · 2 January 2027 · **Source** `exp/00676` (code `8d32385c`) · [Plan](../tasks/00664-event-duo.md) · [Campaign](../../EVENT_SUMMARIES.md)

Does sharing summaries help a local reader see a whole handoff, and what stops duplicate copies from occupying both slots in a recursive summary?

Freeze F674 as packaged by F675. Derive two transfers from the 10,240 original fourth-block cases. For a chain A gives the item to B, then B gives it to C, choose C as the next name after A in the existing ring. Use the same item and advance the second template by three modulo eight. Check the old F674 independent dual control before proceeding. No gradients, added search cues or target positions.

## Local access

Move the two chain clauses together to block positions (j, j+2), j from 0 to 5. Keep the six other blocks in order. Repeat with the two transfers in reverse chronological order. A reader may open one parent containing the two strongest child records from four consecutive block summaries. Rank parents by the sum of those two strengths. Take the earlier position on ties. The downstream check requires both triples from their actual occurrences, regardless of ranking. Keep their source order to distinguish a handoff from its reversal. Compare disjoint starts 0 and 4, overlapping starts 0, 2 and 4, and a same-work control at 0, 1 and 4. Compare to unrestricted top two. Use aligned input here to isolate the parent. Report geometric coverage (4/6, 6/6 and 5/6), eligibility given the leaf outputs, gains and losses. Call local overlap useful if both orders beat the same-work control by at least ten points, with at least 95% of the global control. This is evidence under a local read constraint only.

## Overlap at every level

Use the first of the eight objects per actor pair, retaining all 16 variants (1,280 examples). At positions 3 and 5 place the handoff, the reversed chain or a literal repetition of the same first transfer. Move through the eight cuts as in F675. Use eight-piece windows at step two. Track a zero-based window index and three selected word offsets relative to the window alongside the 12-byte record for attribution. Test disjoint and overlapping four-child parents recursively and keep the best two at each node. Compare no duplicate handling, one per originating window, one per triple of copied token IDs, and one per triple of absolute copied positions. Use stable ties by earlier leaf. Compare to a flat two-best scan for each matching rule. Duplicating the same words in a new sentence should count twice, copying one occurrence across adjacent windows only once.

A promising recursive rule must recover both exact occurrences on at least 90% of each stream, including identical repeats, and match the flat application of the same rule. Report best available proposals, aligned and worst offsets, wrong duplicate winners and metadata cost. An incorrect third proposal is still a competitor. No claim of language reasoning from a correct pair. A failed threshold is a negative result. Keep the F674 baseline regardless.

Verify chronological and source labels, disjoint actors where required, all placements and the original 10,224 F674 dual successes. Pass ideal, repeated and damaged records through actual reductions before measurement. Reject missing subgroups or inconsistent provenance. One frozen fit, no additional training, 45-minute maximum. The original panels were already used for development.

## Result

**Sharing a child made a pair accessible locally and also created duplicate evidence.** Under a one-parent read limit, regular overlap matched unrestricted selection. In the end-to-end test with two slots at every merger the same strongest leaf reached the root twice in every case without duplicate handling. Preserving source identity recovered both events in 30,320/30,720 cases across the three panels. We used explicit field positions predicted by the writer. Ground-truth positions were reserved for evaluation.

[Inspect individual pairs and repeated copies](/home/user/data/research/llm-fundamentals/2027-01-02-events/pairs.html) · [Explore single-event windows](/home/user/data/research/llm-fundamentals/2027-01-02-events/overlap.html)

## Where a pair fits in one parent

Each order includes six placements of 10,240 examples. Number positions from zero. The local reader can use the strongest pair inside one four-child group. The evaluator checks both events in their original temporal order by sorting the selected source addresses.

| Group starts | Four-child reads | Possible placements | Both forward /61,440 | Both reversed /61,440 | Rate per order |
|---|---:|---:|---:|---:|---:|
| 0, 4 | 8 | 4/6 | 40,908 | 40,908 | 66.58% |
| 0, 1, 4 | 12 | 5/6 | 51,135 | 51,135 | 83.23% |
| 0, 2, 4 | 12 | 6/6 | 61,362 | 61,362 | 99.87% |
| Unrestricted scan | 8 | 6/6 | 61,362 | 61,362 | 99.87% |

Each placement had 10,227 usable pairs after encoding. Regular overlap gained exactly 10,227 successes over the matched extra group at placement 3, losing none. The gain was entirely explained by where the groups fall. At matched coverage the reader recovered every available pair. Three stored parents cost 72 payload bytes versus 48 for two, before provenance and child links. With these eight children the unrestricted scan is cheaper than the overlapping groups. This test demonstrates an advantage when the reader must select one local group. It does not demonstrate better global retrieval, inference of ownership or an advantage over an unrestricted scan.

## When the same child arrives twice

Step two at the text level creates 29 candidate records from each 64-piece passage. Overlapping groups of up to four advance by two at **every** summary level. Counts shrink from 29 to 14, 6, 2 and 1. A shared node can have multiple paths to the root. At each parent keep the strongest candidate and the strongest eligible runner-up. With a duplicate key, discard every other copy of the winner's key before choosing that second candidate. A node may send only one valid record. Break score ties by earlier originating window. For a total ranking and fixed identity rule the two best distinct keys in a union can be computed from the best two distinct keys of each child. The independent scan checks that property.

The three panels each have 1,280 cases at eight offsets. Forward uses A → B then B → C. Reverse presents the same two sentences in opposite order. Repeat presents A → B twice at distinct positions.

| Parent groups | Exclude another copy by | Forward /10,240 | Reversed /10,240 | Repeat /10,240 |
|---|---|---:|---:|---:|
| Disjoint | No exclusion | 8,440 | 8,528 | 10,204 |
| Overlap | No exclusion | 0 | 0 | 0 |
| Overlap | Leaf address | 8,440 | 8,528 | 10,204 |
| Overlap | Three copied IDs | 10,040 | 10,084 | 0 |
| Overlap | Three copied positions | 10,040 | 10,076 | 10,204 |
| Flat | Three copied positions | 10,040 | 10,076 | 10,204 |

All keyed reductions, with and without overlap, returned identical ranked leaf addresses to the corresponding flat scans. With no key, both slots contained the same originating window on all 30,720 overlapping cases. With a window key alone, two different windows still chose the same three positions in 1,600 forward and 1,548 reversed cases. A word key cannot distinguish a genuine repeat from an extra view of one occurrence. It did recover eight more reversed cases than the position key. That is a cost of keeping separate occurrences eligible.

The source key passed the 90% floor in each panel. At even and odd offsets respectively, correct counts per 1,280 were 1,230 and 1,280 forward, 1,239 and 1,280 reversed, 1,271 and 1,280 repeated. Every panel had both correct leaf proposals available in all cases. The remaining 400 errors were selection losses. The three chosen positions are a useful identity here because each role consists of a single word. Paraphrases and coreference can still produce separate keys for one real event.

### Cost and scope

Two stored messages cost 24 bytes before provenance. Each 12-byte message comprises three pairs of vocabulary ID and FP16 score. The implementation uses indices into immutable leaf storage, including copied positions. The archive stores three single-byte absolute positions per leaf on these short passages and single-byte root indices. A self-contained pair can carry two single-byte starts and six single-byte relative offsets for 32 bytes total here, or use larger addresses for long streams. These are storage counts, excluding tensor overhead. An internal parent reads up to four children with up to two records each. Overlap introduces 23 internal nodes and 89 child references versus 11 nodes and 39 references for disjoint grouping. A shared child needs only one computation.

The position rule should be the overlap reference for this controlled task. The selected data use one object in the recursive test, a deterministic next actor and short rendered clauses. Some second pairs can have appeared in development. Success on these generated chains cannot establish free-form memory or reasoning. A new test should change sentence length and event spacing.

## Verification and reproduction

All original 10,224 independent dual successes reproduced before scoring. The controlled placement, deletion and recurrence tests passed. No weights changed. On one RTX 3090 the shared cache encoded 40,692 distinct windows in 11.16 seconds including setup. The pass took 13.08 seconds total. These are offline costs for the combined experiment. We reran the full scoring pass and verified all saved arrays. [Independent CPU code](../dev/event_memory/duo_audit.py) rebuilt both panels from F674, checked the words at every index and reproduced all winners across 48 local and 288 recursive cells, including the unkeyed multiplicities by counting paths. Topic tests passed before and after.

Run `make all OUT=/fresh/duo` with F257, F258, F612 and F674 available. The original used local mirrors, `make check`, admission under `events676`, then `make fit audit`. The fit target scores the frozen model. Run `make gallery` for the pair explorer. [Archive](/home/user/data/research/llm-fundamentals/exp_00676/001_duo/) · [Two-slot implementation](../dev/event_memory/pair_record.py)
