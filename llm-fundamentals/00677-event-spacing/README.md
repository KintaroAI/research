# F677 · How far can overlap stretch a frozen event record?

**Verified stress test** · 2 January 2027 · **Source** `exp/00677` (code `36bf9c4a`) · [Plan](../tasks/00665-event-spacing.md) · [Campaign](../../EVENT_SUMMARIES.md)

Does the two-slot source-position rule survive variable clause lengths, different handoff spacing and genuine repetitions?

Freeze F674 as loaded by F675 and use F676 two-slot merging by the three copied positions. Use new generated streams. No updates, role hints, supplied boundaries or labels in the model. Compare eight-piece windows advancing by 8, 4, 2 or 1. Add a matched 15-window control choosing starts just after punctuation and one piece later, then filling to budget in step-four order. Include the passage start and prioritize all immediate sentence starts before adding offset views. At every higher level read four consecutive summaries every two. Check against a direct scan of scored windows.

## Cases and decision

Generate 16 actor triples with distinct members at seed 677 and pair each with all eight objects and the first six F674 phrasings. Start with a templated transfer A to B and a different phrasing for B to C. Also swap the two sentences, or repeat the first verbatim. For each event compare length seven (omit Then), eight (unchanged), nine (add little), ten (add little red) and eleven (add little red and put again before the preposition). Place a full eight- or nine-piece neutral prefix, gaps of zero, seven or sixteen pieces, and enough neutral continuation to reach 64. Only existing single-piece vocabulary is allowed. Preserve the original role span as ground truth even if no window can hold it.

Each length has 13,824 paired cases. Measure both triples at their original occurrences. Report structural coverage, at least one faithful proposal for each, and correct selection of both, then losses by stream and gap. As in F676 require at least 90% complete pairs in each stream at a given length to call that length reliable. Report whether the 15-window alternative reaches the same floor at lower work. A stride-one failure when coverage is full points to scoring or ranking. A nine-piece span cannot be copied by this writer. The longest case must give zero true successes. Do not count this structural negative control against shorter cases.

Verify actual tokenization and roles for each length, a known lossless path, reversal failure, repeated source handling and the impossible geometry. Reproduce the F676 keyed forward baseline on its aligned offset before proceeding. Stop on broken checks or inconsistent rankings. One frozen fit, no refit, 45-minute cap. New combinations use previously studied vocabulary and are a stress test, not an independent natural-text benchmark.

## Result

**Only the eight- and nine-piece lengths cleared the per-stream floor.** A schedule using sentence starts reached 13,788/13,824 (99.74%) for each. At ten, even a window containing exactly the right words can lose to a higher scoring partial view. At eleven the three required positions span nine pieces, so no single eight-piece view can ever copy them together.

[Explore lengths, candidate coverage and missed events](/home/user/data/research/llm-fundamentals/2027-01-02-events/spacing.html) · [See how repeated paths were handled](/home/user/data/research/llm-fundamentals/2027-01-02-events/pairs.html)

### Both events preserved at their exact source positions

All schedules use four-child parents advancing by two throughout the hierarchy. Each forwards at most two records with different triples of copied positions. Compare the 15-window regular step-four control with the last row at equal encoder work. The last row includes all viable sentence starts using observed periods, then one-step offsets from those starts in order until full, finally filling remaining slots from the regular step-four grid. This is a different punctuation schedule from F675’s period endings. The model receives eight pieces per window.

| Text schedule | Windows | 7 pieces | 8 pieces | 9 pieces | 10 pieces | 11 pieces |
|---|---:|---:|---:|---:|---:|---:|
| Step eight | 8 | 31.26% | 97.62% | 16.62% | 0.00% | 0.00% |
| Step four | 15 | 44.29% | 97.32% | 16.62% | 0.00% | 0.00% |
| Step two | 29 | 77.46% | 95.81% | 74.62% | 19.24% | 0.00% |
| Step one | 57 | 75.97% | 98.06% | 89.58% | 38.74% | 0.00% |
| Sentence starts plus offsets | 15 | 54.09% | 99.74% | 99.74% | 91.49% | 0.00% |

Each length uses 13,824 passages in three streams. All schedules passed at length eight. Only the sentence-start schedule passed at nine. Its overall 91.49% at ten conceals 4,068/4,608 (88.28%) for each direction and 4,512/4,608 (97.92%) for repetitions. We required at least 90% for each stream. The shorter seven-piece form omits “Then”. The result depends on wording and the surrounding tokens as well as physical length. No schedule worked across the whole range.

### Distinguishing three failure stages

Covered means some window can contain each event’s three positions. Proposed requires a leaf to select those positions for each event. Kept requires both proposals in the two final slots. Count the two events independently for coverage and availability. A correct pair requires both in chronological order, including two separate occurrences when wording repeats. The last column splits kept counts across zero, seven and sixteen intervening pieces, each out of 4,608.

| Length | Schedule | Covered | Proposed | Kept | Forward / reverse / repeat | By gap |
|---:|---|---:|---:|---:|---|---|
| 7 | Step eight | 4,608 | 4,322 | 4,322 | 1,428 / 1,440 / 1,454 | 2,161 / 0 / 2,161 |
| 7 | Step four | 6,912 | 6,490 | 6,123 | 2,051 / 2,072 / 2,000 | 1,797 / 2,165 / 2,161 |
| 7 | Step two | 13,824 | 13,024 | 10,708 | 3,454 / 3,553 / 3,701 | 2,967 / 4,021 / 3,720 |
| 7 | Step one | 13,824 | 13,547 | 10,502 | 3,355 / 3,499 / 3,648 | 2,913 / 3,808 / 3,781 |
| 7 | Sentence starts plus offsets | 13,824 | 13,266 | 7,478 | 2,148 / 2,288 / 3,042 | 1,992 / 2,734 / 2,752 |
| 8 | Step eight | 13,824 | 13,495 | 13,495 | 4,481 / 4,491 / 4,523 | 4,494 / 4,507 / 4,494 |
| 8 | Step four | 13,824 | 13,495 | 13,453 | 4,461 / 4,469 / 4,523 | 4,452 / 4,507 / 4,494 |
| 8 | Step two | 13,824 | 13,680 | 13,245 | 4,373 / 4,404 / 4,468 | 4,302 / 4,454 / 4,489 |
| 8 | Step one | 13,824 | 13,788 | 13,556 | 4,474 / 4,506 / 4,576 | 4,388 / 4,582 / 4,586 |
| 8 | Sentence starts plus offsets | 13,824 | 13,788 | 13,788 | 4,596 / 4,596 / 4,596 | 4,596 / 4,596 / 4,596 |
| 9 | Step eight | 2,304 | 2,298 | 2,298 | 766 / 766 / 766 | 0 / 2,298 / 0 |
| 9 | Step four | 2,304 | 2,298 | 2,298 | 766 / 766 / 766 | 0 / 2,298 / 0 |
| 9 | Step two | 13,824 | 13,708 | 10,315 | 3,479 / 3,461 / 3,375 | 2,179 / 3,997 / 4,139 |
| 9 | Step one | 13,824 | 13,824 | 12,384 | 4,136 / 4,186 / 4,062 | 3,200 / 4,592 / 4,592 |
| 9 | Sentence starts plus offsets | 13,824 | 13,824 | 13,788 | 4,596 / 4,596 / 4,596 | 4,596 / 4,596 / 4,596 |
| 10 | Step eight | 0 | 0 | 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| 10 | Step four | 0 | 0 | 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| 10 | Step two | 4,608 | 4,608 | 2,660 | 909 / 920 / 831 | 489 / 0 / 2,171 |
| 10 | Step one | 13,824 | 13,824 | 5,356 | 1,498 / 1,530 / 2,328 | 100 / 2,619 / 2,637 |
| 10 | Sentence starts plus offsets | 13,824 | 13,824 | 12,648 | 4,068 / 4,068 / 4,512 | 4,216 / 4,216 / 4,216 |
| 11 | Step eight | 0 | 0 | 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| 11 | Step four | 0 | 0 | 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| 11 | Step two | 0 | 0 | 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| 11 | Step one | 0 | 0 | 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| 11 | Sentence starts plus offsets | 0 | 0 | 0 | 0 / 0 / 0 | 0 / 0 / 0 |

### Why did additional views hurt?

For length ten, the positions run from the first person's name through the second person's name, spanning exactly eight pieces. Only one window can cover each. Both the full 57-window scan and the 15-window schedule guided by periods produced **both correct proposals in every passage**. They differ in which incorrect proposals can compete.

In a [post-hoc recount](../dev/event_memory/competition.py) of the same outputs, the full scan lost one event in 7,554 cases and two in 914. Among its 9,382 incorrect winning records, 4,587 combined words from both transfers, 4,454 mixed transfer and background words, and 341 drew from only one transfer. With no gap, just 100/4,608 pairs survived. No incorrect winner tied the weaker true candidate.

The sentence-start schedule lost one event in 1,080 cases and two in 96. All 1,272 incorrect winners assigned the very same name position to both roles. This differs from the F676 duplication problem. F676 handles two records describing the same source. Here one record can be internally inconsistent. Excluding such candidates is a useful controlled diagnostic to try next. Any constraint on distinct people needs a separate self-transfer control. The current panel always has three different people in a chain.

### How to use the result

Keep overlap at every level and merge copies by source. First test whether the necessary positions can fit in any leaf. For covered events, test whether extraction and ranking preserve them separately. Equal candidate budgets can give different results. For the widest spans the next mechanism must permit larger windows or combining roles from different child records. Changing the current maximum or its stride alone cannot recover an event that is never proposed.

## Scope, verification and reproduction

Each stream crosses 16 seeded actor triples, eight objects and six renderings, with a second wording three templates later modulo six. We tested two prefix lengths and three gaps. The same person can appear in the neutral surroundings. Filler wording is limited to variations on “Later … found …”. Punctuation is reliable, every tested role fits in one subword, and the writer already knows the vocabulary. The first sentence begins only after an eight- or nine-piece prefix. These position conditions explain why disjoint blocks at length eight score well here while F675's uniform offset comparison exposed a much lower rate. The rows are related cases. This is a controlled stress test of stored records, with no training, archive search, or closed exam.

The check round-tripped all 69,120 F257 sequences and verified exact target positions. A synthetic lossless path solved all 768 repeated controls and the reversed roles solved none. F676’s aligned forward test reproduced 1,230/1,280. The RTX 3090 pass encoded 148,066 distinct blocks in two batches in 32.62 seconds including setup. The full scoring pass took 38.33 seconds. Cost is shared across schedules. We replayed the GPU pass against every saved array and independently checked the event directions from the shared actor. The [CPU audit](../dev/event_memory/spacing_audit.py) rebuilt every schedule and all 345,600 ranked pairs by direct scan. Topic tests passed before and after. The additional attribution was run separately on the saved arrays and is included in `make audit`.

Run `make all OUT=/fresh/spacing` from this directory with F257, F258, F612 and F674 archives. The original used local mirrors, `make check`, admission under `events677` and `make fit audit`. The target named `fit` is frozen evaluation only. Use `make gallery` to build the offline length comparison. [Raw results and scores](/home/user/data/research/llm-fundamentals/exp_00677/001_spacing/)
