# F285 · Can a nearby summary preserve both the object and who gave it to whom?

Freeze the readers and compare search only. Use [F276](../00276-subword-open/README.md)'s 16-ID query and 64-ID passage sizes. F278 matched natural synopses to text, but some events appeared beyond the excerpt. F271 used exact reversals, but the actors and grammar could reveal a positional shortcut. Here every passage states one transfer explicitly. The query either paraphrases that transfer or gets an argument wrong. A perfect transfer parser and a perfect object dictionary each solve only one part.

This is a finite synthetic stress test. No fitting, parameter changes, development split selection, closed exam or claim of ordinary language understanding. The words in this open probe can be familiar from training. The object substitutions are fixed before testing and are held apart across the two *views*, not withheld from the original reader.

## Small complete design

Each gallery has the four possible combinations of two object concepts and two transfer directions, A→B or B→A. Use four queries and four passages, independently permuted with NumPy default RNG 2851. Keep a single query grammar and a single passage grammar within each gallery. Repeat that gallery under **all four** query/passage grammar combinations. This counterbalances matching and reversed mention order exactly for every person, concept and position. Index and compare passages separately, without jointly solving the permutation.

For an A→B transfer use the following templates. Exchange A and B for the reversal. Each capital letter variable represents a complete word. Q is the query noun and P is its more concrete or alternate expression. Generate each surface form directly, with ordinary punctuation and spaces.

* Query giver first. “Today A gave a small Q to B while they were playing at the park.”
* Query receiver first. “Today B got a small Q from A while they were playing at the park.”
* Passage giver first. “At the park, A handed a little P to B during their game today.”
* Passage receiver first. “At the park, B received a little P from A during their game today.”

The target is the direction of the handoff during play. Ownership or a permanent gift is irrelevant. Example query “Today Tim gave a small dog to Tom while they were playing at the park.” Correct event “At the park, Tom received a little puppy from Tim during their game today.” The role foil is “At the park, Tim received a little puppy from Tom during their game today.” The other two contain a kitten. Require the role reversal to have the same multiset of both words and actual token IDs. Q and its P differ and neither can be the other's rival. No actor name appears in any distractor background.

Insert the event at positions 1, 2, 3 and 4 in this fixed list, preserving the other sentences in order. Join the four sentences with one space. The event occupies exactly one complete 16-ID child. Every candidate in a gallery uses the same location. Nothing can be inferred from the position within an episode. These backgrounds never mention the objects.

1. “The sun was shining in the sky and the wind was blowing through the leaves.”
2. “Some children were running on the grass and others were playing by the big tree.”
3. “There were a few clouds high in the sky and the grass was very green.”

Use eight disjoint actor pairs. Tim/Tom, Ben/Sam, Max/Bob, Joe/Alex, Jack/Dan, Rob/Jim, Fred/Leo, Adam/Ted. One repeated structural pattern is intentional. Each row in the table is a separate matched comparison. Never offer an object outside its row. The first four are loose lexical substitutions, the rest one-way category entailments. A mug is a kind of cup in this context. These mappings are adequate for the rival choice but do not prove exact interchangeability.

| Row | Query → passage | Other query → passage |
|---|---|---|
| 1 | rabbit → bunny | rock → stone |
| 2 | bicycle → bike | picture → photo |
| 3 | hat → cap | cup → mug |
| 4 | bag → sack | dish → plate |
| 5 | dog → puppy | cat → kitten |
| 6 | flower → rose | bird → parrot |
| 7 | toy → doll | fruit → banana |
| 8 | coin → penny | insect → beetle |
| 9 | instrument → flute | tool → hammer |
| 10 | animal → mouse | snack → cookie |
| 11 | gem → diamond | plant → cactus |
| 12 | vegetable → carrot | container → box |

The full product is 12 noun rows × 8 actor pairs × 4 grammar cells × 4 event locations = 1,536 episodes. Each gives 4 forward and 4 backward choices, 12,288 decisions with reuse. There are **768 distinct queries and 3,072 distinct passages** in the main panel. A separate easier noun-repeat control replaces only the query noun with P. This uses the same passage gallery. This controls the object synonym gap while leaving the role challenge intact.

CPU-only tokenizer check on 30 December with the frozen F257 tokenizer used both Q and P in both writers to test every substitution. All 1,536 unique short strings were exactly 16 IDs, and all 6,144 corresponding long strings were 64. No model was scored. The main panel uses half of each family of strings. A second check found 1,536 unique event slices, one shared background per location, and ID count ties in all 1,536 main galleries. Check all lengths, event offsets and training overlap again.

## Measurements

* **Topic** matches a query to two stories with the same transfer direction but a different object. Correct choice needs the substitution. Also report the same-word condition.
* **Roles** compares the two stories with identical objects and opposite transfers. Report separately for same and opposite mention order and all four syntax combinations. Always matching the first actor scores 100% in two cells and zero in two, averaging exactly 50%.
* **Both** ranks all four options. Record correct, same object but wrong roles, right roles but wrong object, and both wrong. Always choosing the right object and guessing roles averages 50%. Show the fraction of complete galleries with all four uniquely correct in both directions.
* For every contrast, reuse exactly the same score matrix, transposing for backward. Give each maximal choice within 1e−9 equal credit. Always keep ties. Return rates and pair margins by forward/backward, grammar cell, lexical row, actor pair, event location and noun-repeat condition. Keep all text, episode permutations, score matrices, packets and row-level records. Report variance and top packet share on unique keys only.
* Show the exact same test on event-only 16-ID passages as a **secondary isolation control**. Use the event slice, including any leading space token as it appears in the story. Separately calibrate with the existing 16-ID validation center. Do not use event position for the primary search. Event-only success plus 64-ID failure points to dilution, position or nesting effects but cannot isolate a cause.

Report centered FP64 cosine with the original F276, F283 or F284 length-specific validation centers, plus uncentered as a check. Store keys through each original serialization. A gallery contains no target array or position hint during key formation. Run one writer pass per unique string and expand by an auditable deterministic lookup. No model comparisons conditioned on decoding success.

## Readers and limits

1. Mandatory lexical baselines are word- and ID-count cosine, F278 character trigrams and first-mentioned actor. Actor-only decisions by literal ID count must split exactly equally. Object scores by count cosine can be biased by name or filler repetition, so check count norms and require the resulting 50% object baseline on the paraphrase panel. Add an untrained rule that reads the verb direction, plus a literal noun comparator. It should get perfect roles and tie on paraphrased objects. A second parser with the 24-entry dictionary must recover all four from raw text in both directions. Also score a foil that intentionally flips the verb direction on **one** side, giving zero roles. This is easy to solve with a tiny dictionary. The question is whether the frozen key already expresses the distinction.
2. Include F258 centered contextual means on original IDs, F263 Mean direct roots and F283/F284 terminal Next, Synopsis and Shift keys. Add F284 raw roots for all three fits to distinguish adaptation and projection. Use **F284 Synopsis projected** as primary. Require all checkpoints and their validation archives before scoring. Negative F284 retention alone is not a reason to omit it. Keep comparisons to F258, F283 and Next even on failure. Grammatical event structure may generalize despite limited noun mapping, or vice versa.
3. Packet check. Decode each stored detail root with its own reader. Independently parse decoded event positions for giver, recipient and noun. Flag unparseable outputs and wrong field combinations separately. Report intact required arguments on all rows, exact 16-ID events and the joint rate of selecting the right destination **and** recovering all arguments. Repeat the parser on uncompressed tokens and on known role swaps first. A reading failure limits claims about what is still in the detail packet. It does not invalidate a direct measurement of search accuracy. Also report F263 immutable detail for the adapted search condition. It costs another checkpoint. Do not try to decode projected keys as if they were detail roots.
4. Later discrete root readers can use these fixed strings. Defer until one continuous arm has a clear positive control. A failure of the continuous ranking leaves little signal for a compression comparison.

## Decision, inference and blockers

All lexical rows are hand-selected. This is a complete census of the panel. Treat estimates as descriptive. Repeated permutations and sentence locations are not independent trials. Compute 5,000 paired draws with seed 2851 by independently resampling the 12 **whole lexical rows** and 8 **whole actor pairs** with replacement, then evaluating their Cartesian product with all templates, decisions and locations intact. Show the 2.5th and 97.5th percentiles as sensitivity to panel composition. Also show worst leave-one-lexical-row-out score. No p-values from 12,288 independent trials.

Before running, define a strong joint success as follows.

* F284 Synopsis projected reaches at least 60% separately on both object and role rivals with 95% lower bounds above 50% and forward and backward estimates both above 50%. This follows the 60% matched-rival screen of F283. For roles, **both** same- and reversed-mention strata must exceed 50%. A high aggregate alone cannot establish order robustness.
* Require four-way credit exceeding 50% and a panel-composition lower bound over 50% for a claim beyond a solver that gets just one factor right and guesses the other. Also require paired positive lower bounds over Shift and character trigrams on four-way credit and F284's original key variance and concentration checks. Separately report paired signs vs F258, F283 and Next. Use partial verdicts for nouns and roles even when the joint test fails. Only a further positive bound against F283 supports a benefit of adapting the writer.
* Claims of useful field recovery additionally require the raw parser at 100% and a joint correct-address plus intact-arguments rate above the uniform-choice baseline for that same detail reader. A strong Shift model weakens any claim that matching was responsible for the result. No claim of emergence without the weaker-supervision contrasts.

Before scoring, check every endpoint with a grammar parser independent of the rendering code. Require balanced grammar strata, role-only ID multiset equality, actual 16/64 IDs, exact 16-ID event locality and identical 48-ID background at each position, no duplicates *within* any gallery and unique examples matching the planned totals. Recheck source and checkpoint digests, original F276/F283/F284 replay on fixed validation bytes, packet erasure and isolation on disposable inputs. Verify perfect, tied, reversed and first-actor results, and that independently permuting rows and columns with remapped answers preserves all scores. A new tokenizer or changed rendering needs new admission.

Check informative 16-ID events and queries against contiguous windows in F257 training and all visible F281 fields. Separate actual F281 training batches from its first 16 diagnostic batches. Check all passage/next boundary windows too. Hash complete 16-ID windows including any leading space variants. Do not exclude the deliberately shared backgrounds or require individual nouns to be unseen. On an informative collision stop the novelty claim, retain the panel and disclose exact counts. For a clean novel-event claim replace the entire affected actor pair or lexical row under a new plan before model scoring. Keep the closed exam sealed.

The primary comparison always uses paraphrased queries against full passages. Use separate panels for event-only, repeated nouns and the combination. Require F284 Synopsis projected key variance at least 0.001 and at most 5% dominant packet share on both main fields. Check the decoded actor, verb, preposition and object slots at the known event offset. A misplaced or invalid field counts as an error. Correct argument recovery requires the exact two names in their proper roles and the exact noun. The joint score gives no credit to a wrong address, even when its arguments survive. Position and vocabulary checks are evaluation-only.

Stop the affected comparison if a data, oracle, reproducibility or reader replay check fails. Require independent CPU recount of all votes, stored-key scores and decoded-field outcomes, plus fresh-process reproduction. Cap each command at 40 minutes. One 4090 with reused checkpoints and no optimization should suffice. A single templated handoff and a small table of object substitutions cannot establish open-ended semantics. If nouns transfer and roles fail, next test a separately trained auxiliary role key against an order-only control on unseen constructions. If both work, try genuinely novel sentence structures before quantizing.
