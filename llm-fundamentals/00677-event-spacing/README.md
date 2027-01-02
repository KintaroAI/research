# F677 · How far can overlap stretch a frozen event record?

**In progress** · [Plan](../tasks/00665-event-spacing.md) · [Campaign](../../EVENT_SUMMARIES.md)

Does the two-slot source-position rule survive variable clause lengths, different handoff spacing and genuine repetitions?

Freeze F674 as loaded by F675 and use F676 two-slot merging by the three copied positions. Use new generated streams. No updates, role hints, supplied boundaries or labels in the model. Compare eight-piece windows advancing by 8, 4, 2 or 1. Add a matched 15-window control choosing starts just after punctuation and one piece later, then filling to budget in step-four order. Include the passage start and prioritize all immediate sentence starts before adding offset views. At every higher level read four consecutive summaries every two. Check against a direct scan of scored windows.

## Cases and decision

Generate 16 actor triples with distinct members at seed 677 and pair each with all eight objects and the first six F674 phrasings. Start with a templated transfer A to B and a different phrasing for B to C. Also swap the two sentences, or repeat the first verbatim. For each event compare length seven (omit Then), eight (unchanged), nine (add little), ten (add little red) and eleven (add little red and put again before the preposition). Place a full eight- or nine-piece neutral prefix, gaps of zero, seven or sixteen pieces, and enough neutral continuation to reach 64. Only existing single-piece vocabulary is allowed. Preserve the original role span as ground truth even if no window can hold it.

Each length has 13,824 paired cases. Measure both triples at their original occurrences. Report structural coverage, at least one faithful proposal for each, and correct selection of both, then losses by stream and gap. As in F676 require at least 90% complete pairs in each stream at a given length to call that length reliable. Report whether the 15-window alternative reaches the same floor at lower work. A stride-one failure when coverage is full points to scoring or ranking. A nine-piece span cannot be copied by this writer. The longest case must give zero true successes. Do not count this structural negative control against shorter cases.

Verify actual tokenization and roles for each length, a known lossless path, reversal failure, repeated source handling and the impossible geometry. Reproduce the F676 keyed forward baseline on its aligned offset before proceeding. Stop on broken checks or inconsistent rankings. One frozen fit, no refit, 45-minute cap. New combinations use previously studied vocabulary and are a stress test, not an independent natural-text benchmark.
