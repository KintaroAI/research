# What can a tree of learned summaries remember?

**Six-hour study, 29–30 December 2026 · 22:50–04:50 Chicago**
· [Motivation](LEARNED_SUMMARIES.md#from-subwords-to-summary-vectors)
· [Earlier tree](FOLD_STUDY.md)
· [Previous recursive test](llm-fundamentals/00198-summary-recursive/README.md)

## Goals

Give one tied Transformer 10,000 subwords, two summary requests and
a shared 4,096-entry internal alphabet, with text and symbol output
ranges selected by task. Compare continuous vectors, hard symbol IDs
and simple averaging. Distinguish fewer positions, fewer bits, useful
context and meaning.

1. Qualify the text path and its ability to use a changed name.
2. Pack and unpack short spans without any other path to the source.
   Measure how much a wrong message hurts.
3. Merge ordered children and expand from the root. Score each depth
   given true parents and after recursive expansion.
4. Check for ignored slots, collapsed symbols, overloaded codes and
   unused dimensions. Track whether symbols remain useful over training.
5. Test close messages on unseen examples. Check meaning after decoding,
   swapped roles, similar wording with different meaning and different
   wording for the same event. Compare with word overlap and random matches.

Use one or two starts. Decide from open probes. Keep the closed exam
sealed. The previous byte reader and its 8K throughput apply to a different
vocabulary. Recheck each baseline before drawing conclusions.

## Findings

* [F257](llm-fundamentals/00257-subword-corpus/README.md) · 10,000 text IDs restored all 1,647,312,899 open bytes. The uint16 payload occupied 48.42% of the original file size.

* [F259](llm-fundamentals/00259-subword-slots/README.md) · Vector recovered 97.96% of eight-ID spans, Mean 98.10%. Vector slot one carried the back half. Hard sent the same pair for every input.

* [F260](llm-fundamentals/00260-subword-events/README.md) · Every clause unpacked exactly in both continuous arms, yet cosine picked the reversed transfer on all 4,216 changed-order trials per arm.

* [F258](llm-fundamentals/00258-subword-dense/README.md) · The reader won 118/128 nearby, 93/128 farther and 160/256 transfer pairs. The FP64 measurement passed after an FP32 reduction failed.

* [F262](llm-fundamentals/00262-subword-bits/README.md) · Spread used 4,080/4,096 symbols and recovered 52.81% of subwords, 6.25% of whole spans. Matched interventions passed for all three remedies.

* [F261](llm-fundamentals/00261-subword-prior/README.md) · Vector recovered 97.52% of eight-ID spans and repeated every reversed-order mistake. Hard used 8,909 pairs against one from scratch.

* [F265](llm-fundamentals/00265-subword-consequence/README.md) · Predicting a scripted return fixed 4,216/4,216 reversed-order choices with frozen detail. The name-order control fixed zero.

* [F268](llm-fundamentals/00268-subword-holdout/README.md) · 64 disjoint episodes passed the automated word screen. A blinded reading flagged 21 for possible indirect mentions and reserved a balanced 40 for sensitivity.

* [F263](llm-fundamentals/00263-subword-recursion/README.md) · Mean recovered 1,023/2,048 complete 64-ID spans, Vector recovered 301. Both roots cost 1,024 bytes versus 128 in the input.

* [F266](llm-fundamentals/00266-subword-precision/README.md) · Mean kept 93.56% of tokens at 256 bytes, 36.35% at 128 and 10.05% at 64. All packets remained distinct at every rate.

* [F267](llm-fundamentals/00267-subword-animals/README.md) · Vector recovered every tested animal and action label. Searching across voice and position scored 25.26% against 25% chance. Dense contextual features reached 37.47%.

* [F264](llm-fundamentals/00264-subword-rate/README.md) · With the same parameter count, four groups per slot recovered 11,074/16,384 full spans. Opposite-order transfer search reached only 11.57%.

* [F269](llm-fundamentals/00269-subword-natural/README.md) · Vector recovered all 512 animal words yet matched related ones 25.59% of the time, 23.75% on the preselected stricter subset.

* [F271](llm-fundamentals/00271-subword-roles/README.md) · Original grammar transferred to new names. The altered construction “gave B the object” failed all 2,112 full searches in each actor set in a post hoc check.

* [F272](llm-fundamentals/00272-subword-categorical/README.md) · The shared discrete tree stopped at 10k. Leaf recovery fell to 29.45% and 2,048 distinct roots recovered 12.45% of tokens.

* [F273](llm-fundamentals/00273-subword-future/README.md) · Future found 4,663 of 8,192 true successors among four choices. Natural animal search tied Raw at 25.59%. Shift nearly collapsed despite 8,113 unique keys.

* [F275](llm-fundamentals/00275-subword-synopsis/README.md) · Only 56 of 64 required hard synopsis groups survived. Character trigrams got 60.27% on tied-stem pairs.

* [F278](llm-fundamentals/00278-subword-expanded/README.md) · The six-shard sample passed. Character trigrams alone won 61.04% against equally overlapping rivals in 128 hard episodes.

* [F277](llm-fundamentals/00277-subword-contrast/README.md) · Contrast reached 75.98% four-way successor choice versus 56.92% for MSE. Natural animal transfer still failed at 24.61%.

* [F270](llm-fundamentals/00270-subword-binary/README.md) · Learning through a 64-byte root recovered 69.86% of tokens and no full passages. Two-bit roots restored 91.78% at 128 bytes.

* [F274](llm-fundamentals/00274-subword-protected/README.md) · The protected leaf stayed at 93.90%, but the 12-byte root restored 8.00% of 64 tokens versus 18.04% from one retained leaf and common guesses.

* [F276](llm-fundamentals/00276-subword-open/README.md) · Mean root 50.10%, opening to the query depth 53.42%, real children 53.91%. Character trigrams got 61.04%.

* [F281](llm-fundamentals/00281-subword-matched/README.md) · The matched set passed. On 4,096 reserved stories lexical search reached 52.06% with the next span and 78.60% with the synopsis.

* [F283](llm-fundamentals/00283-subword-bridge/README.md) · Fitting a projection to synopses raised hard pair search from 50.10% to 59.67%. Next got 53.03%. Trigrams still scored 61.04%.

* [F288](llm-fundamentals/00288-subword-edits/README.md) · Both F259 readers edited 2,560 of 2,560 nouns without collateral damage. No analogy worked. Both recursive readers lost Kate throughout.

* [F279](llm-fundamentals/00279-subword-depth/README.md) · The trained tree reached 98.31%, 92.46% and 71.24% at 64, 128 and 256. Only 40.71% of IDs outside the frequent 100 survived at 256.

* [F280](llm-fundamentals/00280-subword-trits/README.md) · Hard 96 and 103-byte roots restored 85.45% and 85.94% of 64 IDs. Only 6 and 11 whole passages survived out of 2,048.

* [F292](llm-fundamentals/00292-subword-integrity/README.md) · F263 Mean lost 810 of 5,281 eligible IDs at the leaf. First natural occurrences confirmed 763 of 776 represented losses.

* [F282](llm-fundamentals/00282-subword-repair/README.md) · Sign plus exact corrections beat bare 14-bit IDs. Simpler radix and Huffman files beat it even without charging its learned reader.

* [F287](llm-fundamentals/00287-subword-context/README.md) · Adding eight exact IDs to Hybrid helped but cost 2.241 bits per future ID against 2.083 for a slightly cheaper real suffix.

* [F294](llm-fundamentals/00294-subword-reopen/README.md) · Opening the least certain quarter scored 79.60%, beating random at 78.01%. Two halves from the outset reached 92.46% at equal read cost.

* [F295](llm-fundamentals/00295-subword-rowrepair/README.md) · Restoring the old word table broke 4,348 of the 4,356 correct Mean markers. Restoring only input lengths helped 22 and damaged 68.

* [F284](llm-fundamentals/00284-subword-adapt/README.md) · The adapted Synopsis key passed at 67.29%, but its reader recovered 0.58% of new and 14.41% of old text. Next scored 56.64% on hard pairs.

* [F285](llm-fundamentals/00285-subword-handoff/README.md) · F284 Synopsis paired related nouns at 80.44% and reversed roles at chance. F284 Next also matched nouns at 81.21%.

* [F286](llm-fundamentals/00286-subword-keyrate/README.md) · Fitted 48-byte addresses retained hard retrieval within five points. The random 48-byte sign control scored 66.94% versus 65.23% fitted.

* [F290](llm-fundamentals/00290-subword-neighbors/README.md) · Four-way cross-word animal retrieval reached 60.42% with Next and 47.92% with Synopsis. Only the 48-byte Synopsis fit met all discrete requirements.

* [F297](llm-fundamentals/00297-subword-roleprobe/README.md) · The supervised role probe reached 49.81% on the Synopsis search key, 68.97% on the F263 root and 97.00% on isolated F263 events.

* [F300](llm-fundamentals/00300-subword-unfold/README.md) · Predicting four child messages raised held-location roles from 50.23% to 68.49%, with no overall gain. Four stored children reached 86.04%.

* [F293](llm-fundamentals/00293-subword-prefix/README.md) · Each direct prefix lost to 48 recent IDs. Mean as a prefix followed 0/512 name edits in both directions and its reopened text followed 333.

* [F289](llm-fundamentals/00289-subword-preserve/README.md) · The two-format reader got 98.63% old and 97.23% new token accuracy, with 65.53% hard search. Practicing only new writes gave 33.82% on old ones.

* [F301](llm-fundamentals/00301-subword-retrieve/README.md) · Two learned reads and 160 recent real IDs each followed 127/512 paired edits. Recent predicted stories better. Known locations gave 352 wins.

* [F303](llm-fundamentals/00303-subword-samepacket/README.md) · Both selected the correct family and returned exact text on 150/336 requests from one saved root. Next located 203 and returned zero intact.

* [F306](llm-fundamentals/00306-subword-symbols/README.md) · Literal ID overlap gave 26.12%. Keeping just the contributions from unequal fields retained 50.30% on related animal words.

* [F307](llm-fundamentals/00307-subword-descent/README.md) · One merged root still located 50.31% but returned 31.72% exactly. Choosing one half early scored 44.16% and 27.48%.

* [F308](llm-fundamentals/00308-subword-second/README.md) · At 54.56% second openings the half gap gave 30.47% joint versus 30.67% full. The location advantage over random remained uncertain.

* [F291](llm-fundamentals/00291-subword-dictionary/README.md) · At 96 bytes Learned reached 86.06%, Fixed 85.57% and Hybrid 85.51%. Only 14/2,048 Learned passages survived intact.

* [F311](llm-fundamentals/00311-subword-recheck/README.md) · G4 recovered 51.26% of absent phrases vs 67.59% overall. Replacing one Mean slot spliced the two intact decodes in 99.82% of positions.

* [F309](llm-fundamentals/00309-subword-categories/README.md) · Twenty-five of 768 excerpts from different stories matched 16-ID training windows. The eight-way panel failed before scoring.

* [F313](llm-fundamentals/00313-subword-filtered/README.md) · Excluding exact matches and resampling found another two matches, then one, then zero. All 768 excerpts qualified for eight-way search.

* [F296](llm-fundamentals/00296-subword-prevention/README.md) · Uniform cut vocabulary losses from 813 to 274. Freeze left 144 but cut exact passages to 21.34%. Neither read old leaf packets well.

* [F298](llm-fundamentals/00298-subword-edges/README.md) · Four hard writes and three hard expansions restored 60.20% of subwords, with 2,048 distinct roots and zero exact children.

* [F302](llm-fundamentals/00302-subword-roletransfer/README.md) · Uniform fixed 688 and damaged 78 argument triples. Expanded role accuracy stayed around 68%. Freezing the word table hurt both.

* [F304](llm-fundamentals/00304-subword-compact/README.md) · A 96-byte record reached 61.33% on hard pairs. Counting wrong addresses as zero, it returned 53.74% of target passage IDs vs 43.48% uniform.

* [F305](llm-fundamentals/00305-subword-roundtrip/README.md) · Mean stayed at 98.00% correct after 16 rewrites, with 1,025 wrong fixed points. Hybrid fell to 73.65% and Edges to 22.28%.

* [F317](llm-fundamentals/00317-subword-borrow/README.md) · Own edits worked in 99.57% for Uniform and 97.97% for Freeze. Borrowed edits gave 3.20% and 48.83%. Analogies still failed.

* [F299](llm-fundamentals/00299-subword-adjacent/README.md) · Training on raw consecutive text reached 49.70% four-way animal retrieval. Protected got 46.73% and preserved old and new reads.

* [F310](llm-fundamentals/00310-subword-breadth/README.md) · Adjacent reached 26.30% against 12.50% chance across eight word groups. Both selected and reproduced 26.43% exactly.

* [F312](llm-fundamentals/00312-subword-widerate/README.md) · The 48-byte dictionary got 37.63% against 34.90% full and 14.99% counting shared symbols. No exact sentences returned.

* [F314](llm-fundamentals/00314-subword-dose/README.md) · Exact passages rose from 1,023/2,048 to 1,649 and 1,843 with four and eight random substitutions. Old leaf messages failed.

* [F315](llm-fundamentals/00315-subword-countwords/README.md) · Co-occurrence counts got 27.86% vs 26.30% for Adjacent. Supplying the relevant word position lifted the count score to 65.89%.

* [F316](llm-fundamentals/00316-subword-doseroles/README.md) · Four reached 78.07% in supervised handoff matching and 60.59% jointly. Eight copied more but missed the role interval.

* [F318](llm-fundamentals/00318-subword-align/README.md) · A 512-dimensional linear map transferred no exact edits into Uniform. Rigid transfer to Freeze reached 76.02% edits and only 0.12% full messages.

* [F320](llm-fundamentals/00320-subword-tworeaders/README.md) · Old markers rose from 36 to 7,727 of 7,808 with original writes on current data. Clean passage recovery fell 2.73 points.

* [F319](llm-fundamentals/00319-subword-tight/README.md) · Eight improved 96-byte root recovery from 86.06% to 86.55%. Only 12 of 2,048 passages were exact.

* [F322](llm-fundamentals/00322-subword-backread/README.md) · Dual decoded 8,733 of 8,747 absent old phrases, fixing 258 and breaking two. The original reader decoded none of Dual’s.

* [F321](llm-fundamentals/00321-subword-repeat/README.md) · A second pair improved exact 64-ID recovery from 55.37% to 91.02%, fixing 758 passages and breaking 28.

* [F323](llm-fundamentals/00323-subword-deploy/README.md) · Opening all Eight messages recovered 372/512 names. Searching for two got 146 and hurt story loss. Providing the location gave 414.
