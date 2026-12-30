# What can a tree of learned summaries remember?

**29–30 December 2026 · Six hours on TinyStories · F257–F323**

[Explore the results](/home/user/data/research/2026-12-30-subword/index.html)
· [Download the offline study](/home/user/data/research/2026-12-30-subword.zip)
· [Browse the experiments](#experiments-by-question)
· [Motivation](LEARNED_SUMMARIES.md#from-subwords-to-summary-vectors)
· [Earlier byte tree](FOLD_STUDY.md)

**A single Transformer learned to pack and unpack a binary tree.**
The biggest improvement came from making the training text harder
to guess. Replace eight of every 64 subwords with random vocabulary
entries and ask the model to copy the changed passage exactly.
On clean text, whole passages recovered from the root rose from
**49.95% to 89.99%**. Training the reader to handle an older format
as well preserved old messages at a modest cost to new ones.

The distinction that mattered most was **what the message must do**.
The most reliable copy took over nine times the storage of the
original packed text. A short discrete key could find related words. In a separate
test, a continuous search key often picked the right object
but scored near chance on who gave it to whom [F285].
For a working memory, keep the source available and test the search
and the reader separately.

## What crossed the interface

[Train a tokenizer](llm-fundamentals/00257-subword-corpus/README.md)
on TinyStories training text only. It round-tripped the open splits
and averaged about four bytes per ID. A [four-layer language
reader](llm-fundamentals/00258-subword-dense/README.md) with
width 256 and four heads provided the reference. Its tied table
holds 10,000 text rows, two request rows and 4,096 internal symbol
rows. Ordinary word prediction scores only text rows. The
main reconstruction runs trained their own weights. [F261] also
tried starting with the trained language model.

1. At each leaf, read eight subword IDs. **Vector** appends two
   learned requests and saves their contextual outputs. **Mean**
   averages the contextual outputs in each ordered half. These are
   hidden vectors after attention. The same two requests can produce
   different messages on every passage.
2. In [the continuous tree](llm-fundamentals/00263-subword-recursion/README.md),
   merge adjacent pairs of messages to represent 16, 32 and then
   64 subwords. Reuse the weights at each level. Each node holds
   two 256-dimensional vectors, rounded to FP16.
3. Discard the text, children and cache. Four output queries expand
   a parent back into two ordered children. Repeat to the leaves.
   Position queries read the subword IDs. The model has to predict
   all positions without the previous true answers. Training scores
   text from multiple depths and the intermediate child predictions.
4. [Replace one slot](llm-fundamentals/00259-subword-slots/README.md)
   or both with unrelated messages. In the leaf model the first learned
   request mostly represented positions 5–8, and the other positions
   1–4. The slots learned different jobs. Ordered means were at least
   as good on short text and much stronger after merging.

## What survived the descent?

| Representation | Subwords | Root bytes | Correct IDs | Entire passage exact |
|---|---:|---:|---:|---:|
| Original Mean leaf [F259] | 8 | 1,024 | 99.74% | 98.10% |
| First pair of discrete IDs [F259] | 8 | 3 | 7.18% | 0% |
| Improved discrete pair [F262] | 8 | 3 | 52.81% | 6.25% |
| Eight discrete IDs [F264] | 8 | 12 | 93.88% | 67.59% |
| Mean root [F263] | 64 | 1,024 | 98.28% | 49.95% |
| Four replacements [F314] | 64 | 1,024 | 99.52% | 80.52% |
| Eight replacements [F314] | 64 | 1,024 | 99.79% | 89.99% |
| Eight plus old-reader practice [F320] | 64 | 1,024 | 99.73% | 87.26% |
| Learned discrete root after Eight [F319] | 64 | 96 | 86.55% | 12/2,048 |
| Deeper Mean [F279] | 128 | 1,024 | 92.46% | 2/1,024 |
| Deeper Mean [F279] | 256 | 1,024 | 71.24% | 0/512 |

The 64-subword comparisons use the same 2,048 passages. The short
and deep tests use their own grouping. The deeper model predates
the random-substitution improvement. Training times and objectives
differ across rows. **64 IDs fit in 112 bytes** at 14 bits each.
Storage excludes weights, shared dictionaries and search keys.
[F282] also found a simple training-frequency Huffman code
smaller than the exact neural record with error corrections.

**The copying improvement.** [F296] and [F314] used the same initial
checkpoint, 30,000 updates, 960,000 passages and training schedule.
One replacement gave 57.08% complete reads. Four and eight eliminated
all 813 measured vocabulary losses on the reference test. More
unpredictable text could change which words are practiced, reliance
on local context or both. The reason for the gain is unresolved.
[F321] repeated the comparison with new tree rows, a new training
order and new report offsets. Exact passages rose from 1,134 to
1,864 of 2,048, or **55.37% to 91.02%**. The gain was 35.64
percentage points [33.45, 37.84] across paired passages.
The initial leaf weights were shared across both studies.

**Three kinds of failure.** [F259] originally wrote the same pair of
symbols every time. Training the code rows through the decoder and
encouraging use of the dictionary helped [F262]. But 2,048 distinct
root codes still gave only 12.45% ID recovery in [F272]. Protecting
the leaf kept 93.90% at eight IDs and just 8.00% from the root [F274].
Even a stable sequence can be wrong. After 16 cycles of decoding and
rewriting, all 2,048 [F305] Mean passages had stopped changing and
1,025 were wrong. Measure symbol usage, information recovered and
correctness after rewriting separately.

## Can the reader still understand yesterday's messages?

[F314] Eight could read 7,807/7,808 fresh vocabulary markers but
only 36 from the old leaf messages. With [F320] Dual, a frozen copy
of the original writer encoded each **current** training block as
well. The same live reader practiced both. Training needed an extra
writer and decoder passes, with no historical example log. Dual
read 7,727 old markers, including only 82/126 low-frequency ones.
It lost 56 clean passages versus Eight, net.

[F322] tested the original recordings on 8,747 complete phrases
absent from the original training text. Each cell counts exact
eight-subword messages.

| Reader ↓ and writer → | Original | Eight | Dual |
|---|---:|---:|---:|
| Original | 8,477 | 0 | 0 |
| Eight | 0 | 8,746 | 0 |
| Dual | **8,733** | 0 | 8,745 |

Dual repaired 258 originally wrong phrases and broke two. The
original reader could not open Dual's messages. These are checks
across one model change, and the messages here are leaves. A
similar protection also helped 64-ID roots during adaptation
for search [F289]. Reusing an old *edit* was harder [F317] [F318].

## Do near messages have related meanings?

There was a clear counterexample. In [F260] **all three sentences
read back perfectly**. The left-to-right position of the names
dominated the nearest choice.

| Sentence | Similarity to the first message |
|---|---:|
| Then Ben handed the pen to Sue. | 1.0000 |
| Then Sue got the pen from Ben. | 0.5815 |
| Then Ben got the pen from Sue. | **0.7030** |

**Associations emerged under additional training.** The Next
key trained on continuations of stories chosen using metadata.
It matched puppy to dog and similar pairs in 60.42% of four-way
tests [F290]. On a broader test of 768 excerpts
absent verbatim from training, chance was 12.5%. We rejected
the first panel when [F309] found 25 exact training matches.
[F313] supplied the clean replacement before scoring. The words could
still be familiar. Each query had eight candidates. A simple
co-occurrence table [F315] performed comparably to the key trained
on adjacent text [F310].

| How the search key was learned | Related word found | Also recovered every destination ID |
|---|---:|---:|
| Reconstruction alone | 13.41% | 11.72% |
| Adjacent text | 26.30% | 0% |
| Word co-occurrence | 27.86% | No decoder |
| Supplied synopses | 34.90% | 0% |
| Synopses with both message formats practiced | 28.91% | 26.43% |

**Discrete IDs mostly worked through their vectors.** On the
same choices [F312] stored a 48-byte search address. Matching
identical symbols gave 14.99%. Comparing reconstructed vectors
gave 37.63%, still 37.37% when ignoring fields with identical
codes. The address alone cannot recover text. It used more space
than the 28-byte packed excerpt and required 4 MiB of shared
tables. This is evidence for shared geometry. There is no clear
evidence of an internal word for dog.

**Relations needed a different reader.** In [F316], after four
substitutions, a separately fitted supervised reader of expanded
messages scored 78.07% on scripted handoff directions. The
old F263 readout on the same expanded children got 50.85%.
The eight-substitution version copied better but gave a less
certain improvement on roles. New wording, senses and transfer
without supervision remain open.

**Search inside a single message.** On four-way animal choices
[F307] found the relevant quarter 50.31% of the time after expanding
the whole root. Picking one half before expanding it gave 44.16%.
Only 31.72% of full expansions both chose correctly and restored
the entire selected snippet, down from 44.64% with all four
original messages available. Keeping the children can matter.

## Does this change the next word?

[F293] replaced 512 earlier IDs with 16 vectors, leaving a 32-ID
suffix unchanged. A trained adapter to the frozen language model
followed **zero of 512** name changes with Mean. Decoding the roots
back to text first brought this to 333. The intact 544-ID reader
got 374. Winning requires changing the preferred name in both
directions. Each name is a single subword in this test.

[F323] kept the same reader, earlier passages and search locations.
It changed the copier. The strong Eight model restored **372/512**
paired wins when every passage was opened. It shared 371 wins
with the full reader. Opening every message restored the full
context length, so this gives a measure of information survival.

| Earlier context read | Original text | Original Mean | Eight | Dual |
|---|---:|---:|---:|---:|
| All eight | 374 | 333 | 372 | 372 |
| Two selected by search | 149 | 135 | 146 | 148 |
| Two most recent | 127 | 121 | 127 | 127 |
| True cue location and latest other block | 416 | 380 | 414 | 416 |

[F301] searched using the last 16 subwords. Only 166 pairs had the
cue selected under both edits. Against the two most recent exact
blocks, Eight with two search results gained 3.71 points on names
[−0.39, +8.01] and cost an extra 0.141 bits per ordinary story
target [0.128, 0.154]. The selective reader missed both criteria.
The last row receives the true answer location and can discard
distractions. [Inspect the 512 pairs](/home/user/data/research/2026-12-30-subword/names.html).

## Recommendation

Keep exact subwords at the leaves, with a learned address for
selecting older text. Preserve the local suffix unconditionally.
The next test should vary where a name matters, include histories
without a useful remote cue and compare against the same budget of
recent exact tokens. Charge for writing, searching, reading and
storing the index. A scan of eight passages gives no evidence
about search time at a million tokens.

## How much confidence to place in this

* These 67 records include data qualification, audits, frozen tests
  and training runs. Many steps build on one checkpoint, the same
  open prompts and decisions made after earlier results. Several
  comparisons have a single training seed. The closed exam stayed
  sealed. Paired intervals quantify variation across examples.
* [F311] found 7,637 of 16,384 short phrases verbatim in training.
  Exact recovery without those phrases was 96.91% for the continuous
  leaf and 51.26% for the 12-byte version. A document split alone
  can overstate generalization.
* These are small English story tests. We have yet to establish a
  useful free-running language, long-term memory across revisions,
  multimodal grounding or an end-to-end speed advantage.

## Reproduce

Start from a report below. Each links its plan, source and
archived result. The Makefile runs the tests. Use the exact
Git tag and fresh output folder, with the upstream archives listed
in that Makefile. The [offline guide instructions](llm-fundamentals/dev/subword_browser/README.md)
cover rebuilding the HTML, checking the archive and replaying the
views. The ZIP includes the reports, code and scores. Weights,
corpora and raw arrays stay in the research data directory.
With those inputs, use the [CPU checker](llm-fundamentals/dev/subword_browser/recheck.py)
to run the tests and recount all 67 archived results. It requires
the expected rejection at F309.

## Experiments by question

### Packing subwords into learned summaries

[Use this method](TOOLBOX.md#packing-subwords-into-learned-summaries)

* [F257](llm-fundamentals/00257-subword-corpus/README.md) · 10,000 text IDs restored all 1,647,312,899 open bytes. The uint16 payload occupied 48.42% of the original file size.
* [F258](llm-fundamentals/00258-subword-dense/README.md) · The reader won 118/128 nearby, 93/128 farther and 160/256 transfer pairs. The FP64 measurement passed after an FP32 reduction failed.
* [F259](llm-fundamentals/00259-subword-slots/README.md) · Vector recovered 97.96% of eight-ID spans, Mean 98.10%. Vector slot one carried the back half. Hard sent the same pair for every input.
* [F261](llm-fundamentals/00261-subword-prior/README.md) · Vector recovered 97.52% of eight-ID spans and repeated every reversed-order mistake. Hard used 8,909 pairs against one from scratch.
* [F262](llm-fundamentals/00262-subword-bits/README.md) · Spread used 4,080/4,096 symbols and recovered 52.81% of subwords, 6.25% of whole spans. Matched interventions passed for all three remedies.
* [F263](llm-fundamentals/00263-subword-recursion/README.md) · Mean recovered 1,023/2,048 complete 64-ID spans, Vector recovered 301. Both roots cost 1,024 bytes versus 128 in the input.
* [F264](llm-fundamentals/00264-subword-rate/README.md) · With the same parameter count, four groups per slot recovered 11,074/16,384 full spans. Opposite-order transfer search reached only 11.57%.
* [F279](llm-fundamentals/00279-subword-depth/README.md) · The trained tree reached 98.31%, 92.46% and 71.24% at 64, 128 and 256. Only 40.71% of IDs outside the frequent 100 survived at 256.
* [F311](llm-fundamentals/00311-subword-recheck/README.md) · G4 recovered 51.26% of absent phrases vs 67.59% overall. Replacing one Mean slot spliced the two intact decodes in 99.82% of positions.

### Pricing a discrete memory tree

[Use this method](TOOLBOX.md#pricing-a-discrete-memory-tree)

* [F266](llm-fundamentals/00266-subword-precision/README.md) · Mean kept 93.56% of tokens at 256 bytes, 36.35% at 128 and 10.05% at 64. All packets remained distinct at every rate.
* [F270](llm-fundamentals/00270-subword-binary/README.md) · Learning through a 64-byte root recovered 69.86% of tokens and no full passages. Two-bit roots restored 91.78% at 128 bytes.
* [F272](llm-fundamentals/00272-subword-categorical/README.md) · The shared discrete tree stopped at 10k. Leaf recovery fell to 29.45% and 2,048 distinct roots recovered 12.45% of tokens.
* [F274](llm-fundamentals/00274-subword-protected/README.md) · The protected leaf stayed at 93.90%, but the 12-byte root restored 8.00% of 64 tokens versus 18.04% from one retained leaf and common guesses.
* [F280](llm-fundamentals/00280-subword-trits/README.md) · Hard 96 and 103-byte roots restored 85.45% and 85.94% of 64 IDs. Only 6 and 11 whole passages survived out of 2,048.
* [F282](llm-fundamentals/00282-subword-repair/README.md) · Sign plus exact corrections beat bare 14-bit IDs. Simpler radix and Huffman files beat it even without charging its learned reader.
* [F291](llm-fundamentals/00291-subword-dictionary/README.md) · At 96 bytes Learned reached 86.06%, Fixed 85.57% and Hybrid 85.51%. Only 14/2,048 Learned passages survived intact.
* [F298](llm-fundamentals/00298-subword-edges/README.md) · Four hard writes and three hard expansions restored 60.20% of subwords, with 2,048 distinct roots and zero exact children.
* [F305](llm-fundamentals/00305-subword-roundtrip/README.md) · Mean stayed at 98.00% correct after 16 rewrites, with 1,025 wrong fixed points. Hybrid fell to 73.65% and Edges to 22.28%.
* [F319](llm-fundamentals/00319-subword-tight/README.md) · Eight improved 96-byte root recovery from 86.06% to 86.55%. Only 12 of 2,048 passages were exact.

### Practicing unpredictable symbols

[Use this method](TOOLBOX.md#practicing-unpredictable-symbols)

* [F292](llm-fundamentals/00292-subword-integrity/README.md) · F263 Mean lost 810 of 5,281 eligible IDs at the leaf. First natural occurrences confirmed 763 of 776 represented losses.
* [F295](llm-fundamentals/00295-subword-rowrepair/README.md) · Restoring the old word table broke 4,348 of the 4,356 correct Mean markers. Restoring only input lengths helped 22 and damaged 68.
* [F296](llm-fundamentals/00296-subword-prevention/README.md) · Uniform cut vocabulary losses from 813 to 274. Freeze left 144 but cut exact passages to 21.34%. Neither read old leaf packets well.
* [F314](llm-fundamentals/00314-subword-dose/README.md) · Exact passages rose from 1,023/2,048 to 1,649 and 1,843 with four and eight random substitutions. Old leaf messages failed.
* [F321](llm-fundamentals/00321-subword-repeat/README.md) · A second pair improved exact 64-ID recovery from 55.37% to 91.02%, fixing 758 passages and breaking 28.

### Reading messages after the writer changes

[Use this method](TOOLBOX.md#reading-messages-after-the-writer-changes)

* [F288](llm-fundamentals/00288-subword-edits/README.md) · Both F259 readers edited 2,560 of 2,560 nouns without collateral damage. No analogy worked. Both recursive readers lost Kate throughout.
* [F289](llm-fundamentals/00289-subword-preserve/README.md) · The two-format reader got 98.63% old and 97.23% new token accuracy, with 65.53% hard search. Practicing only new writes gave 33.82% on old ones.
* [F317](llm-fundamentals/00317-subword-borrow/README.md) · Own edits worked in 99.57% for Uniform and 97.97% for Freeze. Borrowed edits gave 3.20% and 48.83%. Analogies still failed.
* [F318](llm-fundamentals/00318-subword-align/README.md) · A 512-dimensional linear map transferred no exact edits into Uniform. Rigid transfer to Freeze reached 76.02% edits and only 0.12% full messages.
* [F320](llm-fundamentals/00320-subword-tworeaders/README.md) · Old markers rose from 36 to 7,727 of 7,808 with original writes on current data. Clean passage recovery fell 2.73 points.
* [F322](llm-fundamentals/00322-subword-backread/README.md) · Dual decoded 8,733 of 8,747 absent old phrases, fixing 258 and breaking two. The original reader decoded none of Dual’s.

### Finding related words across stories

[Use this method](TOOLBOX.md#finding-related-words-across-stories)

* [F267](llm-fundamentals/00267-subword-animals/README.md) · Vector recovered every tested animal and action label. Searching across voice and position scored 25.26% against 25% chance. Dense contextual features reached 37.47%.
* [F268](llm-fundamentals/00268-subword-holdout/README.md) · 64 disjoint episodes passed the automated word screen. A blinded reading flagged 21 for possible indirect mentions and reserved a balanced 40 for sensitivity.
* [F269](llm-fundamentals/00269-subword-natural/README.md) · Vector recovered all 512 animal words yet matched related ones 25.59% of the time, 23.75% on the preselected stricter subset.
* [F273](llm-fundamentals/00273-subword-future/README.md) · Future found 4,663 of 8,192 true successors among four choices. Natural animal search tied Raw at 25.59%. Shift nearly collapsed despite 8,113 unique keys.
* [F277](llm-fundamentals/00277-subword-contrast/README.md) · Contrast reached 75.98% four-way successor choice versus 56.92% for MSE. Natural animal transfer still failed at 24.61%.
* [F290](llm-fundamentals/00290-subword-neighbors/README.md) · Four-way cross-word animal retrieval reached 60.42% with Next and 47.92% with Synopsis. Only the 48-byte Synopsis fit met all discrete requirements.
* [F299](llm-fundamentals/00299-subword-adjacent/README.md) · Training on raw consecutive text reached 49.70% four-way animal retrieval. Protected got 46.73% and preserved old and new reads.
* [F309](llm-fundamentals/00309-subword-categories/README.md) · Twenty-five of 768 excerpts from different stories matched 16-ID training windows. The eight-way panel failed before scoring.
* [F310](llm-fundamentals/00310-subword-breadth/README.md) · Adjacent reached 26.30% against 12.50% chance across eight word groups. Both selected and reproduced 26.43% exactly.
* [F313](llm-fundamentals/00313-subword-filtered/README.md) · Excluding exact matches and resampling found another two matches, then one, then zero. All 768 excerpts qualified for eight-way search.
* [F315](llm-fundamentals/00315-subword-countwords/README.md) · Co-occurrence counts got 27.86% vs 26.30% for Adjacent. Supplying the relevant word position lifted the count score to 65.89%.

### Testing who did what to whom

[Use this method](TOOLBOX.md#testing-who-did-what-to-whom)

* [F260](llm-fundamentals/00260-subword-events/README.md) · Every clause unpacked exactly in both continuous arms, yet cosine picked the reversed transfer on all 4,216 changed-order trials per arm.
* [F265](llm-fundamentals/00265-subword-consequence/README.md) · Predicting a scripted return fixed 4,216/4,216 reversed-order choices with frozen detail. The name-order control fixed zero.
* [F271](llm-fundamentals/00271-subword-roles/README.md) · Original grammar transferred to new names. The altered construction “gave B the object” failed all 2,112 full searches in each actor set in a post hoc check.
* [F285](llm-fundamentals/00285-subword-handoff/README.md) · F284 Synopsis paired related nouns at 80.44% and reversed roles at chance. F284 Next also matched nouns at 81.21%.
* [F297](llm-fundamentals/00297-subword-roleprobe/README.md) · The supervised role probe reached 49.81% on the Synopsis search key, 68.97% on the F263 root and 97.00% on isolated F263 events.
* [F300](llm-fundamentals/00300-subword-unfold/README.md) · Predicting four child messages raised held-location roles from 50.23% to 68.49%, with no overall gain. Four stored children reached 86.04%.
* [F302](llm-fundamentals/00302-subword-roletransfer/README.md) · Uniform fixed 688 and damaged 78 argument triples. Expanded role accuracy stayed around 68%. Freezing the word table hurt both.
* [F316](llm-fundamentals/00316-subword-doseroles/README.md) · Four reached 78.07% in supervised handoff matching and 60.59% jointly. Eight copied more but missed the role interval.

### Training a search key on paired text

[Use this method](TOOLBOX.md#training-a-search-key-on-paired-text)

* [F275](llm-fundamentals/00275-subword-synopsis/README.md) · Only 56 of 64 required hard synopsis groups survived. Character trigrams got 60.27% on tied-stem pairs.
* [F276](llm-fundamentals/00276-subword-open/README.md) · Mean root 50.10%, opening to the query depth 53.42%, real children 53.91%. Character trigrams got 61.04%.
* [F278](llm-fundamentals/00278-subword-expanded/README.md) · The six-shard sample passed. Character trigrams alone won 61.04% against equally overlapping rivals in 128 hard episodes.
* [F281](llm-fundamentals/00281-subword-matched/README.md) · The matched set passed. On 4,096 reserved stories lexical search reached 52.06% with the next span and 78.60% with the synopsis.
* [F283](llm-fundamentals/00283-subword-bridge/README.md) · Fitting a projection to synopses raised hard pair search from 50.10% to 59.67%. Next got 53.03%. Trigrams still scored 61.04%.
* [F284](llm-fundamentals/00284-subword-adapt/README.md) · The adapted Synopsis key passed at 67.29%, but its reader recovered 0.58% of new and 14.41% of old text. Next scored 56.64% on hard pairs.

### Searching and reopening compact records

[Use this method](TOOLBOX.md#searching-and-reopening-compact-records)

* [F286](llm-fundamentals/00286-subword-keyrate/README.md) · Fitted 48-byte addresses retained hard retrieval within five points. The random 48-byte sign control scored 66.94% versus 65.23% fitted.
* [F303](llm-fundamentals/00303-subword-samepacket/README.md) · Both selected the correct family and returned exact text on 150/336 requests from one saved root. Next located 203 and returned zero intact.
* [F304](llm-fundamentals/00304-subword-compact/README.md) · A 96-byte record reached 61.33% on hard pairs. Counting wrong addresses as zero, it returned 53.74% of target passage IDs vs 43.48% uniform.
* [F306](llm-fundamentals/00306-subword-symbols/README.md) · Literal ID overlap gave 26.12%. Keeping just the contributions from unequal fields retained 50.30% on related animal words.
* [F307](llm-fundamentals/00307-subword-descent/README.md) · One merged root still located 50.31% but returned 31.72% exactly. Choosing one half early scored 44.16% and 27.48%.
* [F308](llm-fundamentals/00308-subword-second/README.md) · At 54.56% second openings the half gap gave 30.47% joint versus 30.67% full. The location advantage over random remained uncertain.
* [F312](llm-fundamentals/00312-subword-widerate/README.md) · The 48-byte dictionary got 37.63% against 34.90% full and 14.99% counting shared symbols. No exact sentences returned.

### Reading compressed history for prediction

[Use this method](TOOLBOX.md#reading-compressed-history-for-prediction)

* [F287](llm-fundamentals/00287-subword-context/README.md) · Adding eight exact IDs to Hybrid helped but cost 2.241 bits per future ID against 2.083 for a slightly cheaper real suffix.
* [F293](llm-fundamentals/00293-subword-prefix/README.md) · Each direct prefix lost to 48 recent IDs. Mean as a prefix followed 0/512 name edits in both directions and its reopened text followed 333.
* [F294](llm-fundamentals/00294-subword-reopen/README.md) · Opening the least certain quarter scored 79.60%, beating random at 78.01%. Two halves from the outset reached 92.46% at equal read cost.
* [F301](llm-fundamentals/00301-subword-retrieve/README.md) · Two learned reads and 160 recent real IDs each followed 127/512 paired edits. Recent predicted stories better. Known locations gave 352 wins.
* [F323](llm-fundamentals/00323-subword-deploy/README.md) · Opening all Eight messages recovered 372/512 names. Searching for two got 146 and hurt story loss. Providing the location gave 414.

[F259]: llm-fundamentals/00259-subword-slots/README.md
[F260]: llm-fundamentals/00260-subword-events/README.md
[F262]: llm-fundamentals/00262-subword-bits/README.md
[F263]: llm-fundamentals/00263-subword-recursion/README.md
[F264]: llm-fundamentals/00264-subword-rate/README.md
[F272]: llm-fundamentals/00272-subword-categorical/README.md
[F274]: llm-fundamentals/00274-subword-protected/README.md
[F279]: llm-fundamentals/00279-subword-depth/README.md
[F282]: llm-fundamentals/00282-subword-repair/README.md
[F289]: llm-fundamentals/00289-subword-preserve/README.md
[F290]: llm-fundamentals/00290-subword-neighbors/README.md
[F293]: llm-fundamentals/00293-subword-prefix/README.md
[F296]: llm-fundamentals/00296-subword-prevention/README.md
[F301]: llm-fundamentals/00301-subword-retrieve/README.md
[F305]: llm-fundamentals/00305-subword-roundtrip/README.md
[F307]: llm-fundamentals/00307-subword-descent/README.md
[F309]: llm-fundamentals/00309-subword-categories/README.md
[F310]: llm-fundamentals/00310-subword-breadth/README.md
[F311]: llm-fundamentals/00311-subword-recheck/README.md
[F312]: llm-fundamentals/00312-subword-widerate/README.md
[F313]: llm-fundamentals/00313-subword-filtered/README.md
[F314]: llm-fundamentals/00314-subword-dose/README.md
[F315]: llm-fundamentals/00315-subword-countwords/README.md
[F316]: llm-fundamentals/00316-subword-doseroles/README.md
[F317]: llm-fundamentals/00317-subword-borrow/README.md
[F318]: llm-fundamentals/00318-subword-align/README.md
[F319]: llm-fundamentals/00319-subword-tight/README.md
[F320]: llm-fundamentals/00320-subword-tworeaders/README.md
[F321]: llm-fundamentals/00321-subword-repeat/README.md
[F322]: llm-fundamentals/00322-subword-backread/README.md
[F323]: llm-fundamentals/00323-subword-deploy/README.md
