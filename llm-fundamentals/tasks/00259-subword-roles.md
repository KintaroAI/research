# F271 · Does the F265 consequence key transfer to new actors and syntax?

[F260](../00260-subword-events/README.md) exposed an actor-order shortcut in [F259](../00259-subword-slots/README.md). [F265](../00265-subword-consequence/README.md) recovered both orders with a frozen detail channel and a key trained to predict who returns the object. All its test names had appeared in fitting. All four source patterns used “to” or “from”. Check whether that result survives changing each cue separately and together. No updates or selection of checkpoints.

## Open test set

Use the F257 tokenizer and require every complete string, including its initial space and final period, to round-trip as eight IDs. Each panel contains all 66 unordered pairs of twelve names and the same eight objects, ball, book, cup, box, toy, hat, bag and pen. Include both transfer directions. Never train or calibrate on these examples.

* **Familiar** uses Sara Billy Daisy Buddy Ollie Lila Jen Leo Jim Joe Bella Mark. Each name appeared in F265 training exclusively opposite a member of the other training group. F265 training, validation and evaluation contained no pairing internal to this list.
* **New** substitutes Tommy Benny Teddy Sammy Fred Nemo Freddy Remy Peter Jerry Mimi Lisa in that order. Each is a single token with between 0.70 and 1.41 times the corresponding familiar name's F257 train frequency. These names were absent from the F265 transfer task and F260 pilot. The underlying text codec may know every name. This is an approximate frequency match. Name changes also change embeddings and story associations.

Each row below describes the same transfer from A to B of object O. Repeat with the roles reversed. All candidates use one of the original four patterns. Compare an original query only with the other original pair of patterns. Compare each new query with all four original patterns, so both a query and its matched candidate can mention A first or B first.

| Slice | Donor mentioned first | Recipient mentioned first |
|---|---|---|
| Original, pair one | Then A gave the O to B. | Then B got the O from A. |
| Original, pair two | Then A handed the O to B. | Then B received the O from A. |
| New verbs | Then A sent the O to B. | Then B took the O from A. |
| Without to or from | Then A gave B the O again. | B was given the O by A. |

For each query and candidate pattern, offer the correct event and its exact actor reversal. Thus each panel has 528 groups, 8,448 distinct input clauses and 25,344 choices per arm. Every panel × slice has 4,224 same-mention-order and 4,224 opposite-order choices. Match orders by the correct candidate. The last slice changes positions, voice and wording together. The word “by” itself supplies a cue. This tests retrieval into a familiar gallery. It cannot establish a specific linguistic mechanism.

## Controls before admission

1. Validate inputs, original hashes and unchanged model code. Check for case-insensitive literal clauses in all three open raw splits, including the derived returns “Later B passed the O to A.” Block on any complete match. This leaves shorter fragments and alternate spellings possible. Confirm the same two target strings and frequencies under the order and consequence interpretations.
2. Reproduce the first 256 F265 report payloads, both key batches and all 2,048 calibration keys per arm. On these archived examples exchange candidate keys while holding their details fixed and exchange details while holding the keys fixed. The chosen address must change on every strict key swap. The words must follow the selected detail.
3. For every new frame and direction require at least 90% exact eight-ID readback and 95% both actors correct after the real frozen detail bottleneck. Exchanging decoded directions must leave at most 5% of actor pairs intact. Require at least 90% exact direct decoding on each orientation of the 2,112 distinct returns. F259 read around 98% of arbitrary spans and all original F260 sources. Allow some shift while keeping a missing actor from dominating. A failed gate blocks interpretation. Never drop a hard example to pass a gate.
4. Check a donor oracle using “from” or “by” against the other frames, a first-mention shortcut, a “to/from” rule which abstains on the last slice, and a direction-blind bag. Expect perfect, 100% same and 0% opposite, perfect then chance, and chance respectively. Test ties, corrupt wires, counterfactual openings, missing detail and the independent recount on synthetic values. No new learned ranks in preflight.

## Frozen comparison

Use the F265 RTX 3090 inference path, BF16 Flash Attention for F259 and FP32 maps with normalized FP16 slots. Compare Vector, Order and Consequence with the exact fitted weights. Produce each 1,024-byte key from its own completed 1,024-byte source message. Vector reuses that message. Subtract each arm's mean over its original 2,048 validation spans and use FP64 cosine of concatenated slots. Neither future words nor the identity of the correct candidate enter this computation. Candidate construction is supplied by the benchmark. Only the chosen physical address selects the original archived detail for decoding. Recheck key and detail exchanges on all choices.

Score nearest matches with half credit at absolute cosine difference ≤1e−9 or zero norm. Open physical address zero within the pair on a tie, with zero strict credit and zero decoded advantage. For each order report half-credit, strict wins, both reversals simultaneously correct, ties, correctly opened exact details after a strict win, and nearer-minus-farther exact eight-ID agreement with the correct original candidate. Report ranks separately where the query and both candidate details were reconstructed exactly, keeping every choice in the primary score. Show both actor positions and object and full returns from decoding each key against the two possible future conventions. Vector's direct read is its source. Report distinct key counts. Compare New minus Familiar by frequency-matched pair and object. Report per-query-frame accuracy.

## Decision and limits

Within each panel and slice require Consequence to meet the [F265](../00265-subword-consequence/README.md) thresholds on **both** orders. Require half-credit accuracy at least 60%, a lower 95% bound above 50%, and positive lower bound on nearer-minus-farther exact agreement. Require every query frame in each order above 50% so one direction cannot hide another. Require opposite-order advantage over Order at least ten percentage points with paired lower bound above zero. Use seed 260 and 5,000 paired bootstrap draws of whole name pairs, preserving the objects and both reversals. Include leave-one-actor ranges. The intervals are descriptive because pairs reuse actors and only a few sentence patterns are present.

Report each of the six cells. Overall success requires all six. A pass on familiar grammar alone supports a narrower result. A failure on the final slice leaves open effects of positions and voice. Even full success would still allow a simple donor shortcut in this grammar. No claim about free text, spontaneous semantic learning or long-term storage follows.

Block on nonfinite messages, broken bindings, failed controls, any mismatch after fresh reload or an independent CPU recount disagreement. Keep one evaluation and one exact verification, with each model command under 25 minutes. Use only the open corpus and no closed exam.
