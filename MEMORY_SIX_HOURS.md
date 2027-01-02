# Continuous memory experiments · 1–2 January 2027

**Complete · 45 studies, F623–F667.** The six-hour window ran from
01:11 to 07:11 UTC on 2 January (19:11–01:11 Chicago). One RTX 3090,
CPU replays and open data. The closed exam stayed sealed. The
[offline notebook](/home/user/data/research/llm-fundamentals/2027-01-02-memory/index.html)
includes positive and negative results. Several studies use the same
archived model outputs, so their results are dependent.

## What to build next

Keep retrieval, disambiguation and reading separately measurable. A
useful memory can surface the right passage and still reverse who did
what. Start with a bounded similarity search, then use a known
detail of the question to check the candidates. Verify the remaining
constraints before answering. Keep a path back to the original event.
The parts have passed different tests. Their combination is a proposal.

### What the five initial questions taught us

1. **Where to spend another comparison.** Widening the last cut
   recovered 392/470 conversations versus 388 for widening the first
   at equal work. The interval included zero. Keep both as controls
   ([F623](llm-fundamentals/00623-e5-budget/README.md)).
2. **Scaling.** At 131,072 passages and 1,010 comparisons per lookup
   the chronological and similarity trees preserved 267 and 199 of
   580 raw exact hits. The bounded graph with deferred chronological
   edges preserved 529–558 across four orders. It never required a
   chronological rescue here. Stock HNSW shared more hits across orders
   (528 against 493) at higher construction cost. See
   [F624](llm-fundamentals/00624-e5-growth/README.md),
   [F640](llm-fundamentals/00640-e5-placement/README.md) and
   [F652](llm-fundamentals/00652-e5-deferred/README.md).
3. **Learned summaries.** Predicting missing paragraphs lost 16
   hits to a displaced target at the planned unseen depth. The final
   four gained 35 net article hits. The middle selection accounted
   for 32 on average. On conversations this recipe reached
   383/470 versus 388 with averaging. Keep means as a control
   ([F625](llm-fundamentals/00625-e5-latent/README.md),
   [F657](llm-fundamentals/00657-e5-stages/README.md)).
4. **Finding a second fact.** Following a mentioned title raised
   complete evidence from 633 to 835 of 2,417 questions. Following
   another link when available, with the runner-up as fallback,
   reached 877. Always reading the runner-up yielded 873. The
   difference on hard cases was uncertain. Freeing a protected
   slot exchanged one hard success for one failure in each pool.
   The hard part is getting the missing fact into the candidate set
   ([F626](llm-fundamentals/00626-e5-links/README.md),
   [F645](llm-fundamentals/00645-e5-expand/README.md),
   [F659](llm-fundamentals/00659-e5-slots/README.md)).
5. **Reasoning from memory.** A direct path from the original
   vector raised complete panels with new names and old verbs from
   11 to 87 of 128. Shuffling those features yielded nine. The new
   reader retained all 118 original successes after a vocabulary
   update. In new pairings,
   explicit tokens preserved 442/483 combinations that text solved.
   A separate four-slot experiment showed no complete transfer on
   232 new pair and unused color cases. These experiments differ in
   data, supervision and readout. They do not rank representation
   types in general ([F651](llm-fundamentals/00651-e5-identity/README.md),
   [F656](llm-fundamentals/00656-e5-mixed/README.md),
   [F660](llm-fundamentals/00660-e5-held/README.md)).

### Findings that changed the recommendation

* **Search under a budget.** At 131,072 passages, the six-bit graph
  retained 533–557 of the 580 earlier exact hits in four insertion
  orders. Only 492 of the same hits survived all four. Its saved
  index shrank from about 424 MB to 97 MB. The live graph expanded
  to about 505 MB. Construction plus 934 lookups cost 87.95–88.66
  million similarities per order against 122.42 million for scanning.
  Counts on one archive do not prove a speed advantage or an
  asymptotic guarantee ([F663](llm-fundamentals/00663-e5-six/README.md)).
* **Learning roles.** Rotating partners increased single answers
  from 150 to 296 of 672 on excluded pairs and unused colors. Asking
  the first question twice scored just as well. Both training
  schedules solved zero of 84 complete sets. A model can give the
  right names and still reverse the transfer
  ([F664](llm-fundamentals/00664-e5-partners/README.md)).
* **Using a cue.** In a separate test with explicit predicted words,
  E5 found the source in four results 8,189 times out of 8,192 and
  placed it first 4,357 times. When asked who gave Sarah the red box,
  first check who received it. That check raised correct answers
  grounded in the right event from 4,288 to 7,994. Across all 16
  variations per combination, complete successes went from 1 to
  409 of 512. The hand-written name, role and color index reached 418
  and a supplied source reached 442
  ([F662](llm-fundamentals/00662-e5-cues/README.md),
  [F665](llm-fundamentals/00665-e5-confirm/README.md)).
* **Recognizing absence.** With no fallback, checking the person and
  role rejected 3,723 of 8,192 missing transfers. In 4,387 of the
  4,469 false accepts, the wrong event fit both details and differed
  in color. The hand-written key within four rejected 8,158
  ([F666](llm-fundamentals/00666-e5-absent/README.md)).
* **Checking one more detail.** Holding the role prompt fixed and
  reading only the predicted color as an extra condition reached
  7,982/8,192 grounded answers and 8,133/8,192 correct refusals.
  It gained 4,326 paired successes and lost none. The color was
  always correct in a fixed location. This favorable condition
  will need its own test in natural language
  ([F667](llm-fundamentals/00667-e5-colorcheck/README.md)).

### Next test

Take a small, manually checked set of natural histories. Ask the same
question with the source present, absent and contradicted. Compare
exact search with the bounded graph under the same four-result limit.
First measure how often each offers the right source and whether the
reader can use the original. Then hold the retrieved set fixed while
comparing the first result with a learned cue check and a deliberately
wrong cue. Score grounded answers, justified refusals, conflicts,
similarity comparisons and reader calls separately. The role studies
used exhaustive retrieval over tiny archives and cached answers.
They cannot establish the cost or quality of this combined system.

The [rolling attention cache](CONTINUOUS_MEMORY.md#a-rolling-attention-cache-for-the-continuous-stream)
and [rewinding an unfinished draft](CONTINUOUS_MEMORY.md#rewind-a-draft-and-restart-with-a-cue)
remain design ideas for a single active stream.

### Browse the evidence

Open the [offline notebook](/home/user/data/research/llm-fundamentals/2027-01-02-memory/index.html)
to search all reports and plans by ID, topic or text. It links to 21
interactive examples in the data directory. Start with
[the same question with and without its source](/home/user/data/research/llm-fundamentals/exp_00666/001_absent/index.html#1)
and [a case where an error in the stored sentence misleads the verifier](/home/user/data/research/llm-fundamentals/exp_00666/001_absent/index.html#287).

Rebuild from the repository root with the data directory populated.

```sh
base="$HOME/data/research/llm-fundamentals"
PYTHONPATH=llm-fundamentals/dev llm-fundamentals/dev/venv/bin/python -m e5_memory.window_page \
  "$base" "$base/2027-01-02-memory/index.html"
```

## Study index

| Order | Question | Decision |
|---|---|---|
| 1 | [F623](llm-fundamentals/00623-e5-budget/README.md) · Where should extra search go? | Compare the first and last cuts at equal maximum work. |
| 2 | [F624](llm-fundamentals/00624-e5-growth/README.md) · Can insertion and lookup both grow logarithmically? | Check actual work and accuracy from 1,024 to 131,072 passages against exact search. |
| 3 | [F625](llm-fundamentals/00625-e5-latent/README.md) [F657](llm-fundamentals/00657-e5-stages/README.md) · Does predicting missing information make better summaries? | Compare retrieval, reconstruction and masked latent prediction. Test unseen depth and collapse. |
| 4 | [F626](llm-fundamentals/00626-e5-links/README.md) [F645](llm-fundamentals/00645-e5-expand/README.md) [F659](llm-fundamentals/00659-e5-slots/README.md) · Can the first return lead to a second fact? | Break links and compare extra search on the same evidence pool. |
| 5 | [F627](llm-fundamentals/00627-e5-reader/README.md) [F628](llm-fundamentals/00628-e5-bridge/README.md) [F629](llm-fundamentals/00629-e5-explicit/README.md) [F630](llm-fundamentals/00630-e5-prefix/README.md) [F643](llm-fundamentals/00643-e5-continue/README.md) [F646](llm-fundamentals/00646-e5-acquire/README.md) [F648](llm-fundamentals/00648-e5-colors/README.md) [F654](llm-fundamentals/00654-e5-persist/README.md) [F660](llm-fundamentals/00660-e5-held/README.md) [F664](llm-fundamentals/00664-e5-partners/README.md) · Can a frozen reader reason directly from summaries? | Verify the reader on originals, empty and wrong memory before teaching an interface. |
| 6 | [F631](llm-fundamentals/00631-e5-graph/README.md) [F632](llm-fundamentals/00632-e5-dual/README.md) [F639](llm-fundamentals/00639-e5-cap/README.md) [F640](llm-fundamentals/00640-e5-placement/README.md) [F642](llm-fundamentals/00642-e5-edge/README.md) [F649](llm-fundamentals/00649-e5-pending/README.md) [F652](llm-fundamentals/00652-e5-deferred/README.md) [F655](llm-fundamentals/00655-e5-walk/README.md) · Do time and similarity complement each other? | Compare two paths with one at equal total work. Add conventional indexed RAG and count both insertions and queries. |
| 7 | [F633](llm-fundamentals/00633-e5-second/README.md) · When is another lookup worth its cost? | Spend a fixed extra allowance by uncertainty or independently of it. |
| 8 | [F634](llm-fundamentals/00634-e5-codes/README.md) [F635](llm-fundamentals/00635-e5-rolecodes/README.md) [F658](llm-fundamentals/00658-e5-quant/README.md) [F661](llm-fundamentals/00661-e5-orders/README.md) [F663](llm-fundamentals/00663-e5-six/README.md) · Does quantization keep relationships? | Compare continuous summaries, 4,096 codes and residual information. |
| 9 | [F636](llm-fundamentals/00636-e5-drift/README.md) [F637](llm-fundamentals/00637-e5-moments/README.md) [F638](llm-fundamentals/00638-e5-lexical/README.md) [F641](llm-fundamentals/00641-e5-vocab/README.md) [F644](llm-fundamentals/00644-e5-canonical/README.md) [F647](llm-fundamentals/00647-e5-certify/README.md) [F650](llm-fundamentals/00650-e5-actors/README.md) [F651](llm-fundamentals/00651-e5-identity/README.md) [F653](llm-fundamentals/00653-e5-folded/README.md) [F656](llm-fundamentals/00656-e5-mixed/README.md) [F662](llm-fundamentals/00662-e5-cues/README.md) [F665](llm-fundamentals/00665-e5-confirm/README.md) [F666](llm-fundamentals/00666-e5-absent/README.md) [F667](llm-fundamentals/00667-e5-colorcheck/README.md) · Can old memory survive changes to the encoder or reader? | Evaluate archived codes across versions with a frozen reference. |

Questions 1–5 were the initial priorities. Questions 6–9 followed the
observed failures. The [handoff](REUSABLE_PREDICTORS.md#where-to-resume)
tracks what comes next.

## Results in order

**[F623](llm-fundamentals/00623-e5-budget/README.md)** · Opening 16 pairs reached 392/470 on LongMemEval. Opening 40 groups of eight reached 388 at the same 127,168 comparisons. The wider last selection gained 11 and lost seven against 388 for the narrower tree. Its paired interval includes zero.

**[F624](llm-fundamentals/00624-e5-growth/README.md)** · At 131,072 windows both online trees used 1,010 comparisons. Time retained 267/580 exact old hits and Near retained 199. Both missed 90% retention. The first block favored Time. On newer targets Near retained 28/146 and Time seven.

**[F625](llm-fundamentals/00625-e5-latent/README.md)** · Masked prediction retrieved 7,948/8,439 article targets at the end of search but recovered 383/470 conversations against 388 for averaging. At the unseen merge it got 5,058 against 5,074 with a displaced target from the same article. It missed the primary test.

**[F626](llm-fundamentals/00626-e5-links/README.md)** · A title mentioned only in the first result raised complete MuSiQue evidence from 633 to 835 of 2,417. It fixed 209 and broke seven. Only 9/405 four-step questions had all evidence. The method saw every title in a supplied pool.

**[F627](llm-fundamentals/00627-e5-reader/README.md)** · One E5 event transcribed into eight Qwen positions gave 1,014/1,024 ownership answers and 118/128 complete panels. Text gave 1,015 and 119. The direct city pilot failed even on text with 382/512 and zero complete panels. Main city testing stopped.

**[F628](llm-fundamentals/00628-e5-bridge/README.md)** · With a correct generated owner, asking about “that person” still got only 298/512 city answers. Qwen chose the first listed city 390 times. Zero of 16 complete panels on text blocked the recalled-vector test. Exchanging the generated name cost only 66 answers.

**[F629](llm-fundamentals/00629-e5-explicit/README.md)** · Explicitly repeating a generated owner gave 3,938/4,096 correct owner and city chains from E5, versus 3,942 from text. A program supplies the address and rewrites the question. The reader missed 118 cities even after a correct recalled name.

**[F630](llm-fundamentals/00630-e5-prefix/README.md)** · A four-slot prefix preserved the sign of all 192 transfer reversals in hidden states. Qwen got 392/1,024 ownership answers. The damaged control got 440. Neither solved a panel, versus 118/128 with supervised transcription.

**[F631](llm-fundamentals/00631-e5-graph/README.md)** · HNSW width 32 retained 561/580 old hits at 131,072 windows, averaging 739 comparisons per query. Time retained 267 and Near 199 at 1,010 each. Building the graph cost 428 million comparisons. Counting writes, the graph spent 1.94 times flat work across 6,296 requests.

**[F632](llm-fundamentals/00632-e5-dual/README.md)** · Two trees retained 381/580 exact hits against 325 and 291 for single wider trees at 2,020 comparisons. Scattering the same passages reversed that lead. WideNear retained 211 and Dual 127. Dual preserved only 45 across all four placements.

**[F633](llm-fundamentals/00633-e5-second/README.md)** · With half the second searches, low first similarity recovered 56.8% of 114 available old hits. A small score gap recovered 61.2% against 50% by chance. Low missed its 60% target. The gap fell to 53.8% and 50.1% after scattering the same passages.

**[F634](llm-fundamentals/00634-e5-codes/README.md)** · Four-bit coordinates kept 8,109 of 8,154 original top-four lookups for 388 bytes per key. Product codes kept 7,596 for 32 bytes plus a 786,432-byte book. One ID from 4,096 choices kept only 3,090. Residual product coding lost 14.14 points against direct coding despite better reconstruction cosine.

**[F635](llm-fundamentals/00635-e5-rolecodes/README.md)** · Direct eight-bit coordinates kept 114 of 118 correct ownership panels. Four-bit kept 41 despite 99.45% retention in passage retrieval. All 384 four-bit records were distinct but names degraded. Product codes kept 93.16% of passage hits and zero ownership panels.

**[F636](llm-fundamentals/00636-e5-drift/README.md)** · The reader learned 101 of 128 new ownership panels. It kept only 59 of 118 old successes at 16 updates and none at 64. After 4,096 updates it answered 992 of 1,024 new questions and just 14 old ones. The records and both large models stayed fixed.

**[F637](llm-fundamentals/00637-e5-moments/README.md)** · A 528,392-byte second moment of hidden activations kept 112 of 118 Old panels, versus zero with no protection. Full learned 46 New panels and Diagonal 20. Neither reached 60 on New. Even without protection the fixed features gave just 41. The Old advantage over Diagonal did not exclude zero.

**[F638](llm-fundamentals/00638-e5-lexical/README.md)** · Using one list of 81 training tokens with the protected projection kept all 118 previously correct Old panels and raised New from 46 to 84. Rotating the predicted names erased every panel. Removing protection lost every Old panel. All words were familiar and the system reconstructed a fixed template.

**[F639](llm-fundamentals/00639-e5-cap/README.md)** · A graph with hard limits on inserts and reads kept 545 of 580 exact old hits and used 90.83 million scores including writes. Flat used 222.04 million. Limiting search on the stock graph kept its 561 hits. Cheaper graph construction cost 16 net hits. No complete four-record chains were recovered.

**[F640](llm-fundamentals/00640-e5-placement/README.md)** · The cheaper graph kept 545, 514, 519 and 517 of 580 old hits in four orders. Only 458 were common, against 528 for stock and 45 for two trees. Each order cost less than a flat scan in similarity scores, but all three new orders missed 522 hits. Dual surpassed the cheaper graph when old targets arrived last.

**[F641](llm-fundamentals/00641-e5-vocab/README.md)** · Full vocabulary admission stopped at 252 of 256 out-of-pool self-matches. In Qwen 1,926 ordinary IDs share 56 input embeddings. All 81 training words passed. Four sampled IDs failed. No ownership questions were scored.

**[F642](llm-fundamentals/00642-e5-edge/README.md)** · Preserving two-step paths kept 460 of 580 old hits across all four orders versus 458 before. The change gained 21 and lost 19. The paired interval ranged from −1.88 to +2.74 points. Last and Shuffle missed the 522 per-order target despite fewer isolated passages.

**[F643](llm-fundamentals/00643-e5-continue/README.md)** · On training questions the four-slot reader matched 34 of 64 answers after 128 updates. Text got all 5,376. The required 48 matches were unmet at this checkpoint. Two of eight panels passed. The full comparison stopped before transfer. One alternate wording failed all 16 text pilot panels.

**[F644](llm-fundamentals/00644-e5-canonical/README.md)** · All 337 Qwen probes reproduced the input bytes and every next-token score. Two gaps between distinct inputs were below the required 1e−12. Only 252 of 256 unfamiliar token IDs were restored. The margin check stopped the ownership comparison.

**[F645](llm-fundamentals/00645-e5-expand/README.md)** · A second lookup raised complete evidence on the harder MuSiQue cases from 143/1,165 to 172 following a new link or 166 reading the original runner-up. Only 44 returns differed. The paired interval for Follow versus Parallel included zero. Protected slots blocked 299 of 405 four-source questions.

**[F646](llm-fundamentals/00646-e5-acquire/README.md)** · Four slots learned 60/64 red-box answers at 1,024 updates. They scored 179/448 on the same people and actions with other box colors. The previous checkpoint missed the 48-answer floor by one. No complete panel survived the color change at the end.

**[F647](llm-fundamentals/00647-e5-certify/README.md)** · All 11,520 full-vocabulary choices matched the 81-token pool. The protected projection kept 118/118 old successes and solved 84 New panels. Old names with new verbs passed with 99/128 panels. New names with old verbs failed with 11. Both names survived in 215/384 of those records.

**[F648](llm-fundamentals/00648-e5-colors/README.md)** · Training on four box colors raised answers on four unused colors from 99 to 153 of 256 at 1,024 updates. Complete panels rose from zero to five of 32. Red fell from 60 to 48 of 64. Only the final checkpoint passed. At 768 both unused panels came from one pair of names.

**[F649](llm-fundamentals/00649-e5-pending/README.md)** · Continuing from waiting graph candidates raised common old hits across four orders from 458 to 482 of 580. All 458 survived. The middle-rank control reached 474 at equal scores. The lead was uncertain. Last reached 520, two below the floor.

**[F650](llm-fundamentals/00650-e5-actors/README.md)** · Restoring both original names raised new-name, old-verb panels from 11 to 119 of 128. The repaired reader matched text on all 4,096 choices. Restoring the verb and preposition alone changed no choice. The first name was wrong 162 times and the second 49 in 384 events.

**[F651](llm-fundamentals/00651-e5-identity/README.md)** · A direct E5 path into two actor positions raised new-name, old-verb panels from 11 to 87 of 128. It kept 118/118 original successes and solved 120 New panels. Shuffling the added inputs yielded nine on the hard combination. Sending continuous actor vectors yielded 24 versus 87 with closest words.

**[F652](llm-fundamentals/00652-e5-deferred/README.md)** · Reserving chronological links for a stall raised the worst placement from 520 to 529 of 580 on Cheap. It kept 493 common hits, up from 482 at the same 1,010 scores. Every lookup spent its full allowance on semantic search without using the fallback. The Path graph improved from 488 to 492 with an interval through zero.

**[F653](llm-fundamentals/00653-e5-folded/README.md)** · All 4,608 name choices and 6,144 reader predictions matched F651 under full ordinary token selection. Keeping 81 choices instead allowed a 664,848-byte readout with identical results. The compact matrix only handles the fixed word bank. Both variants retained all errors, including 41 missed panels out of 128 for new names with old verbs.

**[F654](llm-fundamentals/00654-e5-persist/README.md)** · At 2,048 updates four training colors yielded 199/256 unused-color answers and 13/32 panels against 104 and zero for red only. Eight panels passed both final checks. Only one of the five panels solved at 1,024 stayed correct at every later observation. The varied reader scored 61/64 on red against 64 for red only.

**[F655](llm-fundamentals/00655-e5-walk/README.md)** · Semantic search kept 96.21% or more of exact old hits at each of eight sizes. It spent 91.44 million similarity scores with construction, against 222.04 million for flat search. Only 539/580 exact hits survived all eight sizes against 540 with immediate chronological links. Deferral inspected 16.4% more edges. No real fallback occurred.

**[F656](llm-fundamentals/00656-e5-mixed/README.md)** · On previously unpaired people from two learning phases, direct E5 features solved 442/512 combinations across both wordings, against 213 with the earlier readout and 483 on text. The aligned reader missed 41 combinations that text solved. All names were familiar, addresses supplied and the 81-token bank fixed.

**[F657](llm-fundamentals/00657-e5-stages/README.md)** · Across six orders of changing search decisions, the middle cut accounted for 32 of the 35 extra article hits from predicting the true hidden paragraph. On open histories using that training at the last two cuts yielded 379/470 against 372 for the displaced targets and 376 for changing only the top. Both paired intervals included zero.

**[F658](llm-fundamentals/00658-e5-quant/README.md)** · At 131,072 passages four-bit E5 keys kept 545/580 exact old hits at 16.96% of raw graph storage. Building and searching cost 89.13M scores against 122.42M for a scan. Raw graph search retained 558. The compact graph never scored 32 of its 35 misses at the base. Runtime still expanded every key to float32.

**[F659](llm-fundamentals/00659-e5-slots/README.md)** · On larger MuSiQue pools, releasing a protected result changed 31 hard returns but completed one set and broke one. Both rules recovered 143/1,165. The new slot made 18 additional misses repairable in principle. A matching title occurred for only 39 repairable cases under either rule.

**[F660](llm-fundamentals/00660-e5-held/README.md)** · The four-slot projection solved 13/32 practiced pair and unused color panels but 0/232 when familiar people had new partners. Text solved all 232. On those new pairings the four-color answer count fell from 410 to 367 of 1,856 between 1,024 and 2,048 updates. No new pair was solved even on practiced colors.

**[F661](llm-fundamentals/00661-e5-orders/README.md)** · Four-bit retrieval kept 545, 514, 520 and 529 of 580 exact hits. Last and Shuffle fell below the 522 floor. The same-ID intersection fell from 493 raw hits to 460 compressed. Even perfect ranking of the Last candidates could reach only 519.

**[F662](llm-fundamentals/00662-e5-cues/README.md)** · A hand-coded index of recovered names, roles and colors chose 8,099/8,192 right events. It preserved 418/442 previously solved combinations with the address hidden. The archive boundary, grammar and question forms were supplied. Familiar names appeared with new partners. This did not test automatic role discovery.

**[F663](llm-fundamentals/00663-e5-six/README.md)** · Six-bit graphs kept 557, 533, 536 and 538 of 580 exact old hits in four orders. All cleared the 522 floor at about 22.9% of raw disk size. Only 492 of the same hits survived every order against 493 raw and 460 at four bits. The native graph still expands to 504.5 MB.

**[F664](llm-fundamentals/00664-e5-partners/README.md)** · Rotating partners raised the four-slot reader from 150 to 296 correct answers out of 672 on excluded pairs and unused colors. It solved 0/84 complete panels. Giving the first answer for both questions also scored 296. Text solved every panel.

**[F665](llm-fundamentals/00665-e5-confirm/README.md)** · Checking the known participant in four E5 results raised grounded answers from 4,288 to 7,994 of 8,192 and complete combinations from 1 to 409 of 512. Wrong-role confirmation solved zero. A hand-written role and color key within four solved 429. Every archive had an answer.

**[F666](llm-fundamentals/00666-e5-absent/README.md)** · Checking the known role grounded 7,974/8,192 answers but rejected only 3,723/8,192 matched deletions. The role and color rule grounded 8,026 and rejected 8,158. Of 4,469 false accepts with the role check, 4,387 had the right person and role but the wrong color. The rule also changes the role readout.

**[F667](llm-fundamentals/00667-e5-colorcheck/README.md)** · Adding one predicted color token to the same role check raised rejection from 3,723 to 8,133 of 8,192 and grounded answers from 7,974 to 7,982. The color token was correct on all 4,096 records at a fixed position. The full grammar rule solved 56 more pairs.
