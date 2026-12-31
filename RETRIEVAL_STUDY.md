# How can a reader find the right memory and know when to use it?

**30–31 December 2026** · [Previous study](RECSA_STUDY.md) · [Current work](REUSABLE_PREDICTORS.md#where-to-resume)

The frozen 16K reader in [F516](llm-fundamentals/00516-recsa-transferage/README.md)
recovered 88 of 384 interrupted name pairs. Its locator found the right
eight-token group 112 times. Exhaustively scoring candidates solved 103
pairs. Supplying the location solved [297](llm-fundamentals/00514-recsa-confirmage/README.md).
Changing the search can help only some failures. The scoring model itself,
the way the reader uses a detail and the decision to consult memory can
each lose a correct answer.

## Four-hour plan

Run from 22:48 Chicago on 30 December to 02:48 on 31 December. Use
open TinyStories data only. Preserve the closed evaluation for later.
Reuse of existing panels gives development evidence. In paired tests
change the earlier name, keep the question fixed and require both
edits to favor their respective answers. Check full-vocabulary choices
as well. A known address or the union of several proposals is a diagnostic.

1. **Search.** Compare one wide search with two or four different
   groupings sharing the same budget. Measure which address actually
   wins and how many good candidates the scoring rule discards.
2. **Locator.** Train for better discrimination between competing
   passages. Test transfer beyond names and whether the chosen memories
   help predict the next word.
3. **Timing.** Remove the announced question. Compare reading,
   declining and mixing on ordinary text, missing or misleading
   evidence and distant clues. Include the risk to easy predictions.
4. **Compression.** If time permits, compare learned summaries and
   averaging at the same number of reads.
5. **Scale.** Measure real time, maintenance and storage on the same
   path that delivers the accuracy result.
6. **Association.** Test whether a match can guide a subsequent read
   at equal work. The broader [draft revision idea](LEARNED_SUMMARIES.md#can-a-draft-guide-the-next-memory-search)
   remains deferred.

## Experiments

* [F520](llm-fundamentals/00520-recsa-mining/README.md) · Mining a competing mention raised scan hits from 132 to 157 versus 137 after matched random training. Group rose from 112 to 126 with uncertainty.

* [F521](llm-fundamentals/00521-recsa-trigger/README.md) · A .10 probability trigger called on 6.51% of ordinary prefixes, kept 51/88 distant pairs and 13/31 both-first. Equal on all kept 87/88 but just 16/31 both-first.

* [F519](llm-fundamentals/00519-recsa-diversity/README.md) · F519 used 280 scores per question. One, two and four trees solved 24, 23 and 24 interrupted pairs on the same 128 stories. The four-tree selector left nine possible wins unused.

* [F522](llm-fundamentals/00522-recsa-rerank/README.md) · Hard Group reached 150/384 versus 126 originally and 148 when the correction received a different question.

* [F524](llm-fundamentals/00524-recsa-utility/README.md) · Learning predictive utility saved .02432 bits on present stories versus .01876 for Soft. The matched identity model favored eight more correct passages but predicted worse.

* [F525](llm-fundamentals/00525-recsa-call/README.md) · The learned caller retained 82/88 interrupted answers and 31/31 both-first at 14.13% calls. Displaced calls retained 82 and 27.

* [F526](llm-fundamentals/00526-recsa-keyprior/README.md) · A precomputed key score retained 21 of 24 net reranking gains. A question-free scan still hit 57 groups, warning that story openings may be a shortcut.
