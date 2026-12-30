# What should a tree remember, and what should it predict?

**30 December 2026 · [Earlier study](SUBWORD_STUDY.md) · [Interactive results](/home/user/data/research/2026-12-30-tree/index.html) · [Offline guide and source](/home/user/data/research/2026-12-30-tree.zip)**

[Ordering](#why-combine-copying-and-hidden-prediction) ·
[Continual learning](#can-we-preserve-old-memories-during-learning) ·
[Retrieval and bytes](#how-should-a-reader-use-its-past) ·
[Depth](#how-deep-should-we-go) ·
[Meaning](#did-an-internal-vocabulary-appear) ·
[Next step](#what-would-justify-the-next-step) ·
[Evidence](#experiments)

## What to build next

**Keep the words exact and shrink the search index first.** Four-bit
keys and summaries kept the prediction value of the original index at
about a quarter of its size. The reader benefited from keeping a recent-only
prediction available alongside one conditioned on an older passage.

**Train the tree to predict a hidden neighbor as well as reconstruct
its input when local order matters.** This helped a new reader put
fragments back in order. It hurt another test of related words. The
retrieval system used a separately trained key. Keeping old records
readable and keeping them findable also took separate work.

These results come from separate probes. No single
model ran this entire pipeline. The tests used open TinyStories text
and a 10,000-entry subword tokenizer. A subword can be a whole word,
part of a word or punctuation. The closed exam stayed sealed.

### Why combine copying and hidden prediction?

Two trees serve different purposes in these tests.

* A **writer** encodes each group of eight subwords into two vectors.
  A shared Transformer merges pairs of messages repeatedly. Opening a
  parent predicts its children, then their children, down to the words.
  A narrow root can lose information at every merge.
* A **search index** groups records by their learned keys. It compares a
  query to branch summaries and follows promising paths. Each leaf can
  point to exact words. Misrouting and losing a detail during decoding
  have different remedies.

Imagine four shuffled pieces of a sentence. A copier trained on
altered inputs can store each piece in isolation. Predicting a hidden
neighbor gives the writer a second reason to encode how pieces fit.
The target is a continuous representation from a slowly updated
encoder. We tested the forecast itself, then asked what a new
reader could learn from the stored messages.

[F327](llm-fundamentals/00327-subword-sibling/README.md) combined
two losses. On a copying pass, replace eight IDs in each 64 and
recover the **altered** passage. On clean text, show only one of two
neighboring 16-subword pieces plus the direction. Predict the hidden
piece's normalized vector. After each update the target encoder moved
0.4% of the distance toward the live encoder. Given eight standardized
teacher targets as candidates, the model recognized the missing
neighbor in 39.49% of trials.
A target from another passage gave 12.59%, close to chance. All 768
evaluated keys were distinct, but their effective dimension fell
from 24.2 with copying alone to 6.9. The signal became narrower.

[F388](llm-fundamentals/00388-subword-transferread/README.md) discarded
the original forecasting heads, froze each writer, and trained the
same kind of new reader on each set of messages. These readers saw
only four messages at test time, with no access to the teacher or
original text. Training used known orders and gap labels. The score requires all four
16-subword pieces to be in the right order.

| Writer training | Touching pieces | Missing 16 subwords at each join |
|---|---:|---:|
| Copy the altered input | 37.34% | 5.76% |
| Also predict a hidden neighbor | **61.22%** | 5.86% |
| Also train for direction and contrast | **68.91%** | 9.71% |
| Strongest writer, reader trained on random orders | 4.87% | 4.56% |
| Uniform chance | 4.17% | 4.17% |

The second row isolates the extra objective, including its extra
training work. The third changes
several things together. Much of the gain depends on local continuity.
Training across interruptions cost 7.37 points on touching pieces and
gave no clear gain on separated ones in [F394](llm-fundamentals/00394-subword-gaptransfer/README.md).

This effect did not transfer to every task. In [F332](llm-fundamentals/00332-subword-align/README.md),
adding hidden prediction to a model already trained to pair neighbors
reduced related-word lookup from 22.53% to 18.36% and from 25.39%
to 21.61% on two different panels. Test the intended use separately.

**Keep timestamps.** Moving the predicted last piece to the end of
eight shuffled pieces accounted for 93.84% of the improvement in
continuation loss in [F399](llm-fundamentals/00399-subword-ordercost/README.md).
Once the latest piece was known, sorting the other seven still
recovered 71.15% of the *remaining* opportunity. This used 5,040
candidate orders on exact fragments. A backward greedy walk kept
66.03% of that saving in [F402](llm-fundamentals/00402-subword-pinned/README.md).

### Can we preserve old memories during learning?

[F373](llm-fundamentals/00373-subword-scales/README.md) shared one pair
of forecast heads across both 16- and 32-subword pieces. Exact order
of four touching 32-subword pieces reached 49.01% versus 5.19%
when training only on 16-subword pieces. Short-piece accuracy fell
from 68.64% to 62.83%. There was a hidden failure. Almost all newly written text came back, but
the same decoder could no longer read a single complete old record.

[F396](llm-fundamentals/00396-subword-stableforecast/README.md) kept
a frozen copy of the original writer. During training it encoded
the **current** text a second time. The live decoder got an extra
loss for reading that root. There was no archive replay. We tested
the original bytes and fresh writes of the same 2,048 passages.

| Training | Old records read exactly | Fresh records read exactly | 16-subword order | 32-subword order |
|---|---:|---:|---:|---:|
| Continue copying and forecasting | 0 | 1,881 | 62.83% | 49.01% |
| Freeze the whole tree | 1,870 | 1,870 | 59.27% | 38.16% |
| Practice the earlier format | **1,920** | **1,900** | **62.93%** | **50.38%** |

Of the 1,870 initially correct messages, practice kept 1,844 and lost
26. Fixing 76 other messages more than covered those losses in the
total. It also cost extra computation and lost 1.39 points on
interrupted 32-subword order. Each root took 1,024 bytes for only
64 subwords. This is a compatibility test at high precision.

**Which writer should we keep?** After a further 12,288 training
steps, [F403](llm-fundamentals/00403-subword-generations/README.md)
found a large difference between practicing with the latest writer
and keeping the first writer available. The latest-only method still
read 99.742% of individual subwords correctly from the oldest
archive, yet it broke 199 previously correct records.

| Practice source | Original archive | Intermediate archive | New records | Old reads broken |
|---|---:|---:|---:|---:|
| Before further training | 1,920 | 1,900 | 1,900 | — |
| Latest writer | 1,757 | 1,935 | 1,930 | 199 |
| Original writer | 1,946 | 1,914 | 1,949 | 19 |
| Split each batch equally | 1,942 | 1,931 | 1,943 | 15 |

[F411](llm-fundamentals/00411-subword-pairpractice/README.md)
gave each example to just one frozen writer. The two writers
together improved the oldest archive by **9.03 points [7.76, 10.40]**
over the latest writer alone. Compared with keeping only the first,
the change was −0.20 [−0.78, 0.39] there and +0.83 [0.15, 1.51]
on the intermediate archive. This modest extra benefit costs another
frozen tree. We tested only two extensions on similar text.

**Track the index separately.** For 8,192 exact quotations, retrieving
the right record from 1,024 choices fell from 24.80% to 11.58%
after 12,288 practice steps. Rebuilding keys from old roots reached
39.38%, near 39.51% with the original words. Even freezing the tree
left retrieval at 16.96% if the projection changed. Rebuilding
depended on retaining the ability to decode old roots. For the
unprotected model it made search worse, dropping from 11.52%
to 3.75%.
[F406](llm-fundamentals/00406-subword-keydrift/README.md) measured
the drift. [F409](llm-fundamentals/00409-subword-keymap/README.md)
mapped new queries to old keys using pairs of current inputs. That
mapping reached 19.48%. Both writers were needed to fit it. These
search results cover the first continuation only. We have not
tested the index after the second continuation in F411.

### How should a reader use its past?

1. **Preserve a recent exact view.** Search earlier records with
   the [F370](llm-fundamentals/00370-subword-offset/README.md)
   key, then check how well each of two candidates explains the
   visible text. On 3,840 new stories, two checks kept 95.21% of the
   gain from four in [F386](llm-fundamentals/00386-subword-confirm/README.md).
   The same policy helped in a rolling bank, although the fraction
   retained fell to 83.31% for touching passages and rebuilding
   indexes cost more than all reads in [F389](llm-fundamentals/00389-subword-streambank/README.md).
2. **Keep both predictions available.** Combine a recent-only
   prediction with one using the retrieved text. Start the latter
   at 75% weight if accepted and 6.25% if declined. Reweight by
   the likelihood of each newly observed subword. With the source
   present and a gap of 96 subwords, savings over recent text
   alone were .01353 bits per subword for choosing one view,
   .01852 for fixed mixing and .02041 for updating. Two views beat hard selection in all six
   conditions for about 17% more logical reader positions. Updating
   beat the same fixed mixture clearly only at gaps 32 and 96
   with the source available. See [F395](llm-fundamentals/00395-subword-streammix/README.md)
   and [F401](llm-fundamentals/00401-subword-weightupdate/README.md).
3. **Allow a useful match to point to its neighbors.** On 384
   paired stories with an edited name, searching for a record,
   reading its two predecessors and keeping 160 recent subwords
   as a fallback produced 163 strict paired wins. The recent view
   alone gave 116. This kept 114 of 116 nearby and 45 of 46
   previously recovered distant names. Each win requires the
   preferred spelling to follow both versions of the edit. Literal
   search reached 157, so the learned advantage is uncertain.
   [F407](llm-fundamentals/00407-subword-fallback/README.md) reuses
   earlier queries and scores. The 96-subword search and the longer
   fallback are separate views. Both spellings used the same
   retrieval decision. Each trial scored just the next name, so
   the initial weights applied throughout.

[F413](llm-fundamentals/00413-subword-freshnames/README.md)
repeated the last test on 192 disjoint stories. The tree kept all
59 recent wins and reached **82/192** versus **75/192** with literal
search. The gain over recent context was 11.98 points [7.81, 16.67].
The difference between indexes remained uncertain. Only eight name
pairs were used, 177 histories needed padding, and the extra 64
fallback subwords overlapped an indexed passage.

**That gain cost extra work.** The tree used 1,368 logical reader
positions against 160 for recent context. In the earlier matched
160-position final context test, [F325](llm-fundamentals/00325-subword-suffix/README.md)
got only 108/384 versus 116 for recent text. An advantage at equal
total time is still an open question.

**Price what gets stored.** [F408](llm-fundamentals/00408-subword-payload/README.md)
kept the learned shortlist fixed and changed the bytes a reader
actually opened. The two fixed-budget contestants received less
than the 112 bytes needed for 64 literal 14-bit IDs. The gains below
are relative to a 96-subword recent view with the source available.

| Payload | Bytes per passage | Bits saved per new subword | Share of full benefit |
|---|---:|---:|---:|
| Original 64 IDs | 112 | .01876 | 100% |
| Reconstructed from one root | 96 | .00856 | 45.65% |
| Last 54 IDs stored literally | 95 | .01607 | 85.66% |
| Lossless Huffman, variable length | about 76 on average | .01876 | 100% |

Only seven of 24,576 lossless rows per bank exceeded 96 bytes
including a four-byte offset, before charging the shared codebook.
The 76-byte average includes that dictionary. Every method also
used **256 bytes for the search key** per passage, plus tree nodes.
The learned payload got 78.96% of subwords right and only five of
26,496 distinct passages completely right.

**Shrink the keys instead.** [F414](llm-fundamentals/00414-subword-indexbits/README.md)
kept the same exact words, FP16 queries and tree layout.
It rounded both the passage keys and the internal nodes. It then
searched, checked the top two and predicted again on the same stories.

| Stored coordinates | Index bytes per passage | Total with exact words | Source among top two / 3,840 | Bits saved per new subword |
|---|---:|---:|---:|---:|
| 16 bits | 430.6 | 506.4 | 1,283 | .01876 |
| 4 bits | 110.7 | 186.5 | 1,278 | .01929 |
| 2 bits | 57.3 | 133.1 | 1,167 | .01626 |

Four bits saved 74.30% of the index and 63.18% of serialized
storage for the index plus lossless text. This excludes model
weights and workspace.
Both compressed versions passed the 80% prediction-benefit criterion
with paired bounds. The higher average at four bits does not
establish an improvement over full precision. Four bits changed
1,078 winners across 7,680 trials. This is serialized size only.
The reference code unpacks all keys before use.

### How deep should we go?

[F324](llm-fundamentals/00324-subword-deepcopy/README.md)
extended random replacement training up the tree. It kept 1,843
of 2,048 complete 64-subword records versus 1,060 for ordinary
continuation. But at 128 subwords, per-token recovery fell from
91.84% to 90.43%, and at 256 it fell from 68.97% to 64.45%.
Neither recovered a complete 256-subword passage from one root.

**Keep several shallower messages.** On 256 subwords, four 64-subword roots
beat two 128-subword roots by 5.70 points at 384 bytes and 6.21 at
512 bytes. At the higher price 90.75% of subwords survived. Exact
Huffman needed 291 bytes on average. See [F367](llm-fundamentals/00367-subword-shortbits/README.md).
In [F343](llm-fundamentals/00343-subword-breadth/README.md),
doubling storage from 1,024 to 2,048 bytes to cover 512 subwords
with four 128-subword messages preserved 91.54% of individual IDs.
This was a wider set of records, leaving a single 512-subword root
untested. Explicit training with rounded messages mattered too.
[F346](llm-fundamentals/00346-subword-fourbits/README.md) restored
99.70% of IDs using four 64-subword messages and 1,024 bytes with
random replacements, but only 276/512 complete passages.

A different test gave a quotation and asked for the next eight
subwords. At the same 192 bytes for a known 128-subword passage,
two smaller roots raised complete answers in the right location
from 12.24% to 21.31%. Location reached 98.46%. Even with
the correct address supplied, the decoder got 78.99% of individual
IDs and just 21.56% of eight-ID answers completely right.
[F398](llm-fundamentals/00398-subword-twinroots/README.md) separates
the two failures. [F393](llm-fundamentals/00393-subword-repairloss/README.md)
also shows why a cosine near .97 is insufficient evidence for
a readable representation. Its latent-only run stopped early.

With **8,192 stories** competing, the initial search became a
second bottleneck. For 65,536 quotations the right half appeared
first 25.29% of the time and among the top 16 on 61.53%.
Only 5.55% returned all eight subwords at the right address.
[F405](llm-fundamentals/00405-subword-bankread/README.md) used
a full scan. [F410](llm-fundamentals/00410-subword-rerank/README.md)
rescored those 16 candidates using their child keys before opening
one path. This raised complete answers at the right address to
10.72%. Scoring those same 16 finalists on child keys alone
reached 11.19%. Both required the initial full scan.

[F412](llm-fundamentals/00412-subword-packetbeam/README.md)
replaced the dense shortlist search with a bounded tree walk.
At 382 comparisons it gave 2,905 correct answers at the right
address, versus 571 for chronological grouping. That reached just
41.35% of the dense count of 7,026 and failed the 50% target.
At 1,182 comparisons it reached 69.83%, exceeding the 512-comparison
budget.

For aligned verbatim quotes, a simple control was far stronger.
At the same 192 payload bytes, storing six literal prefix IDs
and the eight answer IDs for each of eight positions gave 99.97%
locally in F398 and 94.09% across the bank in F405. That control
knows which fields the query will ask about. It cannot recover every
other word. Learned memory still has to earn its cost on queries
where the wording changes.

### Did an internal vocabulary appear?

**Related words share useful patterns.** In [F331](llm-fundamentals/00331-subword-neighborhood/README.md),
sets of 16 discrete IDs taking 18 bytes picked a related passage
from eight choices 35.27% of the time on 32 fresh words. Exact
matches to the query word were excluded. Simple counts got
27.21%, chance 12.5%. A different dictionary reached 41.41%
using vector similarity but just 15.45% matching its IDs.
Comparing vectors and matching literal IDs can lead to different
conclusions about the same vocabulary.

**The clearest grouping was in a separate search projection.**
Put each word into the same 768 contexts and average the resulting
keys. With no group labels during representation training, nearest
neighbors across word sets matched the intended group for 38/64
nouns, 30/64 verbs and 45/64 adjectives. Stored messages scored
20, 18 and 23. Chance averaged eight. These are familiar words in
many controlled contexts. Single occurrences are much harder. See
[F353](llm-fundamentals/00353-subword-placement/README.md) and
[F358](llm-fundamentals/00358-subword-actions/README.md).

**A related topic is insufficient for a fact.** With both names in fixed positions,
a matcher picked 768 of 768 correct transfers when name order carried the answer and
zero of 768 when the same event required reversing the mentions.
Every sentence decoded exactly. Even an explicitly trained matcher
struggled to reverse unfamiliar verbs. See [F377](llm-fundamentals/00377-subword-handoff/README.md)
and [F378](llm-fundamentals/00378-subword-seller/README.md).
This is evidence for grouping, with a clear counterexample to
general role understanding. No test demonstrated an independent
vocabulary of reusable concepts.

### What would justify the next step?

**Start with a moving index of immutable records.** Write exact
64-subword passages and four-bit search keys. Keep the most recent
passages in a small searchable buffer. Seal complete groups into
trees. Track how much time goes into building, merging and querying
them. Spend a fixed total number of comparisons across the trees.
Preserve repeated occurrences and their times.

1. Reproduce [F389](llm-fundamentals/00389-subword-streambank/README.md)
   with full rebuilds and full keys, then change only key precision.
   Require the lower bound on retained prediction gain to exceed 80%
   at each gap and check missing-source loss separately.
2. Change only index maintenance. Freeze the writer and compare
   incremental updates with rebuilding at every wave. Charge all
   work, including compaction, querying, candidate checks and fallback
   reads. Include exact local context and literal search at the same
   total time, and count bytes during a merge.
3. Only after that works, replace the writer once. Compare saved
   keys, a fitted query map and rebuilding from exact text. Test
   exact quotes, edited names, changed wording and ordinary loss
   separately. Include times when there is nothing useful to retrieve.

For a fixed beam in one balanced tree, the number of nodes visited
per query grows logarithmically with bank size. A reader may still
spend most of its time maintaining the index or running two language
model predictions. We have no end-to-end speed result for this
proposed system.

All confidence intervals here describe variation on the indicated
open examples. Reusing panels to choose later tests, running one
training stream in many comparisons and checking multiple outcomes
limit generalization. The study does not settle performance across
seeds, large vocabularies, real-time continual learning or other
domains.

## Experiments

The six-hour follow-up covered F324–F414. Of 91 registered studies,
46 passed their primary test, 39 were negative and five inconclusive.
[F372](llm-fundamentals/00372-subword-binding/README.md) stopped at
setup when two of 4,608 child reads failed an exactness requirement.
These counts include frozen probes and reanalyses. They are neither
independent replications nor 91 model training runs.

Use the [offline register](/home/user/data/research/2026-12-30-tree/reports.html)
to filter by topic or decision. Open each report for the plan,
controls, source code, exact comparison and limitations. The
[guide source](llm-fundamentals/dev/tree_memory_browser/README.md)
explains how to rebuild it from the archived data. The package includes
the guide, a TSV, [tagged source](/home/user/data/research/2026-12-30-tree/sources.zip),
source hashes, test logs and audit logs. The 521 Python files include
the code named in each setup, the scripts in each tagged Makefile and
their local imports. Models, raw arrays and the runtime are separate.

[Independent source checks](/home/user/data/research/2026-12-30-tree-source-checks.zip)
ran all 91 unit test targets and CPU audits from an extracted copy
against the archived measurements. Fourteen audits initially lacked
the original TinyStories JSON directory. Linking that directory
alongside the byte cache resolved them. Every audit reproduced its
recorded outcome, including the blocked setup. The logs preserve the
initial failures. All 885 experiment files matched the distributed
source. No new training was needed.

The [F333](llm-fundamentals/00333-subword-wordindex/README.md) recount
now handles empty subgroups. [F342](llm-fundamentals/00342-subword-resume/README.md)
separates two diagnostic fields. [F345](llm-fundamentals/00345-subword-twoside/README.md)
disambiguates two voting functions. [F381](llm-fundamentals/00381-subword-traverse/README.md)
separates raw logits from accumulated scores. [F411](llm-fundamentals/00411-subword-pairpractice/README.md)
checks the ordering data through two parent manifests. These repairs
left training and measured results unchanged. The [F400 report](llm-fundamentals/00400-subword-backtrack/README.md)
uses the corrected overlap count at tag `exp/00400-r1`.
Tag `exp/00411-r1` clarifies which earlier measurements the preflight
in F411 reproduced.

* [F325](llm-fundamentals/00325-subword-suffix/README.md) · Protecting 96 recent positions left 108/384 paired wins versus 116 for Recent and 329 with the cue supplied. Ordinary cost rose 0.006 bits.

* [F326](llm-fundamentals/00326-subword-lexicon/README.md) · 18-byte symbol sets found 29.30% of groups and 25.91% with exact return. Rotated training found 10.88%. No clear advantage over counts.

* [F328](llm-fundamentals/00328-subword-fresh/README.md) · With 32 fresh nouns, counts found 27.21% in eight choices and 28.28% related in the nearest ten among 372, excluding same words.

* [F331](llm-fundamentals/00331-subword-neighborhood/README.md) · Fixed learned addresses transfer. The 18-byte symbol set reached 35.94% top-ten precision among 372 excerpts and 48-byte dictionary geometry gave 45.77%.

* [F329](llm-fundamentals/00329-subword-recall/README.md) · Forecast mass located 87.89% of earlier mentions on eligible repetitions, saving 0.221 bits vs capitalization. Unrelated histories cost 0.023 extra bits.

* [F330](llm-fundamentals/00330-subword-referent/README.md) · Only three of eight symbols transferred broadly. Removing 304 reduced instrument retrieval from 26.21% to 17.74%.

* [F327](llm-fundamentals/00327-subword-sibling/README.md) · Masked sibling recognition reached 39.49% with 94.14% fresh whole roots. Group matching stayed at chance. Even copy alone lost old messages.

* [F334](llm-fundamentals/00334-subword-signatures/README.md) · Four IDs classified 38.16% on 32 different nouns, up from 26.15% with one. Full binary prototypes reached 50.26%. Labeled readout on reused stories.

* [F336](llm-fundamentals/00336-subword-beam/README.md) · Grouping boosted top-ten recall to 64.19% at 102/384 comparisons. FP16 parents made the address store over 15 times larger.

* [F332](llm-fundamentals/00332-subword-align/README.md) · Direct comparison found 22.53% and 25.39% on two galleries. Adding teacher prediction hurt both while recognizing 52.23% of hidden neighbors.

* [F324](llm-fundamentals/00324-subword-deepcopy/README.md) · Continuing random replacements kept 89.99% exact 64-ID messages and hurt 256-token accuracy by 4.52 points versus clean training.

* [F339](llm-fundamentals/00339-subword-indexscale/README.md) · Grouped search retained 72.34% of ten nearest neighbors with 430 scores for 98,304 records. Original order retained 10.68%.

* [F338](llm-fundamentals/00338-subword-tinyindex/README.md) · At 384 records, 48-byte parent keys retained 98.76% of F336 recall. Direct signs kept 96.02% with 64 bytes.

* [F333](llm-fundamentals/00333-subword-wordindex/README.md) · With no repeat filter the guard saved only 0.000063 bits per target. Just 210/65,536 predictions met the repetition criterion.

* [F344](llm-fundamentals/00344-subword-direction/README.md) · With two true neighbors, asking for the opposite direction changed only 4.45% of Mixed choices. Balanced accuracy was 50.70%, below Sibling’s 54.99%.

* [F337](llm-fundamentals/00337-subword-mentor/README.md) · Predicting an association teacher reached 16.41% and 23.70%. Visible imitation did better at 20.70% and 30.34%, but missed the first panel and copy tolerance.

* [F343](llm-fundamentals/00343-subword-breadth/README.md) · Two eight-bit messages beat one full-precision root at the same bytes, 91.68% vs 68.97%. Grouping 512 IDs gave 91.54% for twice the budget.

* [F341](llm-fundamentals/00341-subword-forest/README.md) · During background merges recall reached 58.32% with 430 comparisons. Widening to 794 scores recovered 71.18%. Small runs suffered.

* [F335](llm-fundamentals/00335-subword-multistep/README.md) · Supervising generated descendants raised cosine to 0.937 while 256-ID readback fell 0.44 points to 68.52%. The wrong sibling also became more similar.

* [F342](llm-fundamentals/00342-subword-resume/README.md) · Character triples located 92.02% among four stories and saved 0.08247 bits over the suffix alone. Learned signs reached 92.93%. Likelihood reached 100% on contiguous resumes.

* [F347](llm-fundamentals/00347-subword-entry/README.md) · Late records got 21.88% of their nearest hits, versus 66.78% in the oldest position. Protecting them raised recall to 28.56% with an uncertain overall cost.

* [F340](llm-fundamentals/00340-subword-fork/README.md) · Fork raised eight-way forecast recognition to 56.15%. Detach kept search closer to Paired and recognized 52.94%, but both missed 25% on the first word panel.

* [F350](llm-fundamentals/00350-subword-grouping/README.md) · Grouping 64 word profiles without category labels put the right category nearest for 27 words against 8 expected. Weather and instrument branches were strong.

* [F351](llm-fundamentals/00351-subword-origin/README.md) · Neutral contexts alone gave 52.03% purity and 67.19% other-bank accuracy. Literal bags did better at 61.07% and 75%.

* [F348](llm-fundamentals/00348-subword-gap/README.md) · Across a 32-token gap, character triples found 90.11% among four and saved 0.06678 bits per ID. First-token likelihood fell to 29.31%.

* [F349](llm-fundamentals/00349-subword-votes/README.md) · Adding neighbors’ next-token votes hurt across all four lookups. The pilot chose the unchanged reader for every one.

* [F345](llm-fundamentals/00345-subword-twoside/README.md) · Training on both real neighbors improved independent requests to 56.14%. Only 13.76% of predictions correctly distinguished both directions.

* [F353](llm-fundamentals/00353-subword-placement/README.md) · Matched noun retrieval across sets reached 59.38% using the key versus 31.25% for the message. All 50,688 Paired passages decoded exactly.

* [F352](llm-fundamentals/00352-subword-storybank/README.md) · Among 6,144 passages, guarded tree retrieval saved 0.01038 bits per ID when the true record was present and cost 0.00019 when absent. Forced insertion hurt.

* [F355](llm-fundamentals/00355-subword-hidden/README.md) · The reader’s hidden state yielded better voters. A 0.5% memory share saved 0.000893 bits per ID, well below the threshold.

* [F346](llm-fundamentals/00346-subword-fourbits/README.md) · At 1,024 bytes per 256 IDs, four-bit training on unpredictable substitutions restored 99.70% and 276 whole passages. Reading old writes fell to 3.50%.

* [F356](llm-fundamentals/00356-subword-carriage/README.md) · The mean key of four reopened pieces retained .4935 noun purity, 62.50% related words and 95.20% intact edited pieces. Projecting the root got only 45.31% related words.

* [F354](llm-fundamentals/00354-subword-relative/README.md) · Separate past and future projections raised independent direction accuracy from 56.14% to 86.93%. Joint assignment reached 92.14%, versus 52.97% using the wrong visible passage.

* [F358](llm-fundamentals/00358-subword-actions/README.md) · The category screen transferred to verbs and adjectives. Subtracting a neutral second read improved one-occurrence accuracy from 23.1% and 20.7% to 37.3% and 47.3%.

* [F361](llm-fundamentals/00361-subword-shortcut/README.md) · A shortcut recovered the reopened search quality and passed the group screen. Computing the average from original children at write time still lifted individual retrieval from 17.48% to 58.08%.

* [F360](llm-fundamentals/00360-subword-longrecall/README.md) · With 96 missing subwords and 24,576 candidates, combining the tree with rare text matches found 24.09% in four. Rare text alone found 25.20% and cost less.

* [F359](llm-fundamentals/00359-subword-ordering/README.md) · Split got 56.73% of four shuffled fragments in order when touching. With gaps that fell to 6.15%, near the 4.17% chance rate. Student-only scoring was similar.

* [F364](llm-fundamentals/00364-subword-reencode/README.md) · With 99.805% of subwords recovered, re-encoding lifted parent retrieval from 16.81% to 57.82%, near 58.08% at write time. Predicting the original key from a closed parent gave 43.33%.

* [F363](llm-fundamentals/00363-subword-homographs/README.md) · Paired matched 94/128 uses of ambiguous nouns versus 78 with subword counts. It still got 89 with those nouns replaced. Grammar fell to 67 against a simple 107.

* [F365](llm-fundamentals/00365-subword-prekeys/README.md) · The tree of original child keys added seven correct distant passages and displaced 89 of Rare’s 387. Prediction savings fell from .00591 to .00513 bits per ID, with an uncertain difference.

* [F369](llm-fundamentals/00369-subword-chronology/README.md) · Full text got 98.57% touching and 11.28% with gaps, versus 56.63% and 6.18% for Split without teacher targets. Ignoring boundary costs gave 14.86% across gaps.

* [F368](llm-fundamentals/00368-subword-attachments/README.md) · When both meanings appeared in both texts, Paired got 245/256 aligned and 7/256 reversed. The text was intact. Supplying a separate key per named actor gave 81.25%.

* [F371](llm-fundamentals/00371-subword-longpieces/README.md) · The 16-ID predictor ordered 56.23% from original children but 34.30% from recovered children. The closed 32-ID parent got 5.21%. Re-encoding kept the original rate.

* [F357](llm-fundamentals/00357-subword-bitdepth/README.md) · A pair of 128-ID messages recovered 76.04% in 384 bytes versus 25.59% without precision training. No 128-ID span was intact. Lossless Huffman averaged 291.04 bytes per passage.

* [F372](llm-fundamentals/00372-subword-binding/README.md) · Two of 4,608 child reads failed the required exact reconstruction. They were one sentence in two orders. No actor training ran.

* [F362](llm-fundamentals/00362-subword-separate/README.md) · Separate projections preserved 87–88% direction and gained four to five points on both word sets. Private missed one word floor. Isolated lost over five points of direction on the second run.

* [F370](llm-fundamentals/00370-subword-offset/README.md) · Training with lexical distractors gave 389 hits against Rare’s 387, costing .00251 extra bits per prediction. Random distractors raised hits to 442, but the gain in prediction was uncertain.

* [F375](llm-fundamentals/00375-subword-actors/README.md) · Matching synthetic pairs let a new readout align all 5,120 actor pairs on two main panels. Choice accuracy reached 81–83%. The required ten-point advantage over controls failed.

* [F377](llm-fundamentals/00377-subword-handoff/README.md) · The matcher picked 84.64% correctly in matching forms but 16.08% on reversed roles. No inverse pair was correct in both directions. All 1,792 sentences decoded exactly.

* [F376](llm-fundamentals/00376-subword-width/README.md) · Searching 64 branches raised correct shortlists by 10.03 points over a literal lookup. The extra .00088 bits saved per ID remained uncertain. The reader refused 803 correct winners.

* [F367](llm-fundamentals/00367-subword-shortbits/README.md) · Four shorter roots beat two longer roots by 5.70 points at 384 bytes and 6.21 at 512. The best matched accuracy was 90.75%. Lossless Huffman needed 291.04 bytes on average.

* [F378](llm-fundamentals/00378-subword-seller/README.md) · An explicitly taught role matcher got 99.71% on new symbols in familiar constructions. Inverse transfers reached 33.20% on new verbs and 19.53% on charged versus paid.

* [F374](llm-fundamentals/00374-subword-usefulbits/README.md) · The best new 824-byte message gave 250 paired wins against 372 with 823 bytes of exact recent text. RandomFour matched all 374 wins in count but needed 2,104 bytes.

* [F380](llm-fundamentals/00380-subword-accept/README.md) · Calibrating the reader nearly doubled prediction savings. Two reader costs did about as well as adding learned similarities. No clear prediction gain came from those similarities.

* [F366](llm-fundamentals/00366-subword-distance/README.md) · Teaching prediction across a gap gained 1.29 points for Blend and 2.86 for Far. Local order lost 19.95 and 50.39 points. Fresh exact copying stayed above 89%.

* [F382](llm-fundamentals/00382-subword-alias/README.md) · With the words hidden, four contexts produced 31.77% verb and 28.65% adjective classification. Combining them located 8.99% of 64 new instructions. TF-IDF reached 9.84%.

* [F379](llm-fundamentals/00379-subword-arrange/README.md) · A reader trained to order pairs of frozen messages reached 17.64% exact with 16 subwords missing at each join, versus 13.31% judging each separately. The original local predictor still won on touching pieces.

* [F383](llm-fundamentals/00383-subword-finalists/README.md) · Checking two of four candidates preserved 93.75% of continuation savings with 41.92% fewer reader positions. The paired lower bound barely cleared the target. Median retention across 24 alternative splits was 88.32%.

* [F385](llm-fundamentals/00385-subword-fusion/README.md) · Combining literal and learned scores gave 33.07% against 30.73% for literal alone. The interval covered zero. The placement of 16 support words gave 18.75% versus 18.72% for random placements.

* [F384](llm-fundamentals/00384-subword-switchboard/README.md) · The local score often looked strong on interrupted fragments. Switching lost 1.05 points to the original predictor. The alternative fixed mixture reached 30.22%, against 33.72% told the distance.

* [F386](llm-fundamentals/00386-subword-confirm/README.md) · Two checks retained 95.21% of the four-check benefit on 3,840 new stories. The smaller reader budget helped again. The learned search advantage over literal matching remained uncertain.

* [F381](llm-fundamentals/00381-subword-traverse/README.md) · With an exact quote, opening one path found 97.45% of the locations in a 192-byte root. Exact eight-ID answers reached 12.24% versus 12.53% with the address supplied.

* [F391](llm-fundamentals/00391-subword-hedge/README.md) · When a passage was accepted, averaging its predictions with recent text kept 99.00% and 97.20% of savings. Abstaining on the rest limited the extra reader positions to under 1.7%.

* [F388](llm-fundamentals/00388-subword-transferread/README.md) · Changing the frozen writer from copying to hidden prediction raised touching order from 37.34% to 61.22%. Split reached 68.91% touching but 9.71% with gaps.

* [F392](llm-fundamentals/00392-subword-donor/README.md) · Tree Soft saved .01876 bits per subword when present, .00385 more than literal retrieval. Swapping the same winners among questions cost .00561. Rotating the two halves preserved most of the gain.

* [F387](llm-fundamentals/00387-subword-sidecue/README.md) · A clean quote helped repair a continuation. The routed reader got 13.81% exact versus 12.94% for denoising. It fixed 2,771 and damaged 1,745 original answers.

* [F373](llm-fundamentals/00373-subword-scales/README.md) · Sharing prediction training across two tree levels raised direct 32-ID ordering from 5.19% to 49.01%. Short accuracy fell from 68.64% to 62.83%. No whole earlier roots survived.

* [F390](llm-fundamentals/00390-subword-reassemble/README.md) · The short specialist sorted 22.94% of eight touching pieces exactly. A two-level writer got 15.18% using child forecasts and 14.22% after adding candidate parents.

* [F389](llm-fundamentals/00389-subword-streambank/README.md) · With ongoing writes and hidden distances, Two saved .01954, .01402 and .01353 bits at gaps 0, 32 and 96. Rebuilding the learned indexes cost more than all queries and reads.

* [F393](llm-fundamentals/00393-subword-repairloss/README.md) · Text-only correction recovered 9,553 whole answers. Adding a hidden target lost 505 on net. The latent-only checkpoint stopped at 4,000 updates.

* [F399](llm-fundamentals/00399-subword-ordercost/README.md) · Putting the predicted final piece last captured 93.84% of the ordering gain. Just 16 true recent subwords beat all 128 in predicted order by .10606 bits per subword.

* [F395](llm-fundamentals/00395-subword-streammix/README.md) · With 96 subwords missing, mixing the two views raised savings from .01353 to .02041 bits per subword. The tree beat matched literal retrieval at gaps 32 and 96. Its advantage at zero was uncertain.

* [F397](llm-fundamentals/00397-subword-unitread/README.md) · Normalizing hidden-only predictions left 101 complete answers, down from 102. Undoing a synthetic stretch recovered 1,800 answers. Length mattered but could not explain the failure.

* [F394](llm-fundamentals/00394-subword-gaptransfer/README.md) · Giving a writer equal practice at both distances yielded 9.51% ordering across gaps, against 9.66% on Near. Accuracy on touching pieces fell from 74.38% to 67.01%.

* [F400](llm-fundamentals/00400-subword-backtrack/README.md) · Two preceding records raised Tree Soft name wins from 10 to 53 of 384. They gained 46 distant wins and one nearby but gave up 110 near wins relative to the recent window.

* [F401](llm-fundamentals/00401-subword-weightupdate/README.md) · A fixed mix captured most of the gain from two views. At gap 96, savings rose from .01353 to .01852 bits per ID, then to .02041 with online updates.

* [F396](llm-fundamentals/00396-subword-stableforecast/README.md) · Practicing the old format on current text restored 1,920/2,048 earlier roots against zero for ordinary two-level training. Of 1,870 correct earlier reads, 26 broke. Parent order reached 50.38%.

* [F402](llm-fundamentals/00402-subword-pinned/README.md) · Given the latest 16 subwords, ordering the other seven pieces saved .07425 bits per target, 71.15% of the remaining opportunity. Walking greedily got 66.03% of that saving.

* [F398](llm-fundamentals/00398-subword-twinroots/README.md) · Two smaller roots returned 13,964 of 65,536 eight-subword answers at the right address versus 8,022 for one at 192 bytes. Nearly all the gain was in decoding.

* [F404](llm-fundamentals/00404-subword-protected/README.md) · Protecting 160 subwords retained all 116 near wins and added 28 distant wins. Just 8 repeated the earlier 46. Literal lookup added 29.

* [F407](llm-fundamentals/00407-subword-fallback/README.md) · Extending only the recent fallback raised Tree Soft wins from 53 to 163 of 384. It kept 114/116 near wins and 45/46 earlier distant wins. Rare scored 157.

* [F406](llm-fundamentals/00406-subword-keydrift/README.md) · Practice read 1,920 old records exactly but retrieval fell from 24.80% to 11.58%. Rebuilding the keys from those roots restored 39.38%, near 39.51% from fresh originals.

* [F405](llm-fundamentals/00405-subword-bankread/README.md) · With all 16,384 halves in competition, first choice found 25.29%, top 16 found 61.53%. Correct location plus complete answer fell to 5.55%.

* [F408](llm-fundamentals/00408-subword-payload/README.md) · A 96-byte learned root kept 45.65% of the prediction benefit. A literal 95-byte tail kept 85.66%. All 64 IDs fit in about 76 bytes on average with variable-length coding.

* [F409](llm-fundamentals/00409-subword-keymap/README.md) · Pairs of old and new keys from current text let a ridge map recover 59.74% of the decline against the original index. It raised retrieval to 19.48%, still below a full refresh.

* [F410](llm-fundamentals/00410-subword-rerank/README.md) · Scoring child keys on 16 candidates before opening one path raised correct passage from 25.24% to 50.10% and complete answers in place from 5.55% to 10.72%.

* [F413](llm-fundamentals/00413-subword-freshnames/README.md) · On 192 new stories the 160-subword fallback kept 59 recent and 22 older wins and added one. Tree reached 82 against 75 for literal search.

* [F412](llm-fundamentals/00412-subword-packetbeam/README.md) · Grouped search at 382 comparisons kept 41.35% of dense joint answers. With 1,182 it kept 69.83%. At 382 it beat chronological grouping 2,905 to 571.

* [F403](llm-fundamentals/00403-subword-generations/README.md) · The original writer read 1,946 of 2,048 oldest records against 1,757 when protecting the latest. Touching 32-ID order reached 58.25% and 58.03%.

* [F414](llm-fundamentals/00414-subword-indexbits/README.md) · Four-bit search kept 1,278 sources among two finalists against 1,283 at full precision and saved 74.30% of index bytes. Two bits retained 86.70% of prediction gain.

* [F411](llm-fundamentals/00411-subword-pairpractice/README.md) · Practicing with both writers preserved 1,942 original, 1,931 intermediate and 1,943 fresh records of 2,048 each. It broke 15 previously correct original reads.
