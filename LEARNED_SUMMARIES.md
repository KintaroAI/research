# Can a memory become a language?

**User hypothesis · 29 December 2026** · [Communication](COMMUNICATION.md) · [Attention budgets](ATTENTION_BUDGETS.md) · [Masked prediction](MASKED_PREDICTION.md)

[Learning similar summaries for similar passages](RECURSIVE_SUMMARIES.md)
reviews bottlenecks, contrastive learning and masked prediction, then
proposes how to compare them in a recursive tree.

A visual predictor already turns a stream of frames into latent
tokens. A second model could learn to describe **what happened**
over an interval in a handful of tokens. Save those tokens as a
memory, send them to another predictor, or pass several such
descriptions through the same process again. Text can supply the
first inexpensive test of this idea.

Consider two clips. In one, the cursor goes right, clicks and goes
left. In the other, it goes left, clicks and goes right. Both end
where they began. Both contain the same moves. A useful summary
could tell a reader **which location was clicked** even if nobody
asked that question when the memory was made.

## A first working design

```text
video → visual predictor ─┐
                          ├→ ordered latent tokens from one completed interval
 text → text predictor ───┘                   │
                                  Transformer encoder
                                              │
                                  a few summary tokens
                                    ┌─────────┴─────────┐
                           save and retrieve         send to a peer
                                    │                   │
                           Transformer decoder     answer or act
                                    │
                            original token sequence
```

Start with a frozen source model and record the actual latent
vectors, their positions and an independent way to read out what
happened. Pick one layer at first. Use one small Transformer with
a few learned output queries over the interval. A second small
Transformer gets only those outputs and position queries and tries
to restore every original vector. A shared Transformer with
separate read and write queries is a simpler control. Each interval
can see only information available by its end. Keep a short live
window for incomplete events.

Train the compressor and decoder on reconstruction first. Check
that uncompressed vectors can answer the questions and that the
decoder sees neither the original history nor a hidden copy through
a residual connection, a cache or teacher forcing. Hold the source
fixed until this works. Later ask whether old memories remain
readable after the source, encoder or recipient changes.

## What to compare

| Candidate | Question |
|---|---|
| Mean of the interval, then means of consecutive subintervals | How much is already preserved by averaging at this budget? |
| Equally spaced tokens and fixed linear compression | Does a learned nonlinear summary buy anything over simple sampling or projection? |
| Learned encoder and decoder, continuous message | How well can one model reconstruct its own past? |
| Quantized message or a sequence of learned symbols | How few bits are needed, and do symbols keep their uses across contexts? |
| Independent recipient with no original context | Can a different predictor use the memory to answer a question or choose a move? |
| Summary of summaries | Which details survive a second and third compression level? |

A starting grid could use 32 source tokens and 1, 2, 4 or 8 summary
tokens of the same width. Charge the actual number of bits, metadata
and any retained original vectors. For instance a single width-256
FP16 vector costs 4,096 bits. A symbol from a shared vocabulary of
256 possibilities costs 8 bits before codebook overhead. The two
messages each occupy one slot and allow very different amounts of
information. Report shared model and codebook size separately.

## Three tests with different claims

1. **Memory.** Delay the question until after compression. Rebuild
   the latents and score vector error, recovered source tokens,
   prediction changes and rare events. Withhold new combinations
   of familiar objects, actions, labels and positions. Reverse the
   event order and swap who performed each action while preserving
   counts. A low average error can hide the one fact that matters.
   For contextual inputs, even an average might already encode
   order. Measure it on exactly the same source vectors.
2. **Communication.** Freeze the sender. Train a new recipient
   that gets only the message, then ask it a question the original
   decoder never saw. Silence, shuffle or exchange messages between
   matched scenes. Check whether the recipient follows the new
   message in the expected direction. A private code understood
   by one decoder is a useful memory even if this stage fails.
3. **Language-like reuse.** Make symbols scarce. Look for a part of
   a message that consistently describes an object, action, place
   or order. Exchange just that part across episodes. Require the
   recipient to change the corresponding answer and preserve the
   others. Try unfamiliar combinations and a new recipient with
   limited examples. Only then try a shared vocabulary between text
   and vision, using paired events to establish common reference.

## How it could support long-term memory

Store summaries in a hierarchy by time, with links to their source
intervals. A cheap first pass may suffice for a familiar question.
A hard question can spend a [larger read budget](ATTENTION_BUDGETS.md)
to retrieve the original details. A decoded estimate is a prediction
about the past. Label it separately from an exact observation.
If original details are pruned, test whether the model admits
uncertainty about a missing detail instead of inventing one.

Use [a still ceiling with one brief change](LONG_CONTEXT.md#still-scenes-and-rare-changes)
as a stress test. A second stress test is storing summaries, continuing
to train for a long interval, then asking the same delayed questions.
Measure failure from a changing representation separately from
information discarded at write time. Preserving useful records in
external memory and preventing overwriting in weights are distinct
research goals.

## Where to start

Use the [saved attention inputs](ATTENTION_REPLAY.md) for a small
prototype, with additional disjoint material for training and
evaluation. The existing few passages are convenient fixtures and
too small to establish generalization. For an exact association
test use [the two-record task](llm-fundamentals/00184-search-bind/README.md)
only with a qualified source reader. Recover both records after
the question changes. Then repeat with a short cursor trajectory.
Verify the visual encoder preserves the state, move and order
before testing message compression. No claim of an emergent
language follows from a successful reconstruction alone.

## First evidence on text

[F190](llm-fundamentals/00190-latent-message/README.md) stored eight
consecutive states in one learned vector. Explicit order reduced
relative squared reconstruction error from 33.63% to 4.06%. The
original frozen upper layers kept 86.72% of their next-byte choices
at interval boundaries. The 1,024-byte message is smaller than
eight FP32 hidden vectors and substantially larger than the eight
input bytes. The source states depend on earlier context.

[F191](llm-fundamentals/00191-latent-recipient/README.md) trained a
fresh recipient without changing the sender. It recovered 98.51%
of bytes and 89.86% of complete eight-byte groups absent from both
training samples. Mean and Set kept only 0.41% and 4.41% of groups.
Reassigning the messages gave zero exact recoveries. The recipient
learned from direct supervision. This establishes readability in
one model family. The next question is how many bits it used.

[F192](llm-fundamentals/00192-latent-bits/README.md) kept both readers
frozen. Packing four bits per coordinate kept 86.51% of unseen
groups exact with 4.86% relative state error. Two bits preserved
only 42.22% of groups. The 128-byte message is 64× smaller than
the FP32 states and 16× larger than the raw input. Store the
2,048-byte calibration table once per encoder version.

[F193](llm-fundamentals/00193-latent-edits/README.md) stopped on
a failed prerequisite. The unmodified phrase `big cat.` survived
only 24.61% of the time, despite 79% pooled accuracy. Require
each original combination to work before judging an edit.

[F194](llm-fundamentals/00194-latent-pair/README.md) replaced big
with new. The reader restored `new cat.` 947 times in 1,024
contexts and `new dog.` just 163 times. It often returned
`ned wog.`. No edited message was scored in either experiment.
Next use paired readouts on raw and reconstructed states to
locate the error. Keep these failed combinations in the test.

[Explore the study and original attention reads](/home/user/data/research/2026-12-29-search/index.html)

## An append-only tree with a learning reader

**Design proposal · 29 December 2026.** Write each completed summary
once. Let the Transformer keep learning how to find and interpret it.
The old record stays available even if a later reader would describe
the same experience differently.

### What happens on arrival

Keep a recent window exact, including the unfinished block. Once a
complete 128-token block leaves that window, append it as a leaf.
Keep its original tokens, positions and the representations needed
for later reads. Merge the two newest roots whenever they cover the
same number of blocks. Create a parent with links to both children.
Only the list of active roots changes. All earlier nodes survive.

```text
Older blocks, oldest first       Active roots
7 blocks                         [ABCD] [EF] [G]
8 blocks, after H arrives        [ABCD] [EF] [GH]
                                 [ABCD] [EFGH]
                                 [ABCDEFGH]
9 blocks                         [ABCDEFGH] [I]
```

The eighth block creates three parents. The ninth creates none.
No subtree needs rebalancing. A first version could concatenate
the two children's 128 ordered vectors each and average adjacent
pairs, producing 128 vectors for the new parent. Keep equal summaries
at [separate addresses](ATTENTION_BUDGETS.md#when-a-phrase-occurs-twice).

This combines two earlier ideas. [F203](llm-fundamentals/00203-attention-idle/README.md#matched-causal-history)
merged equal ranges in [streaming replay](llm-fundamentals/dev/attention_idle.py#L91)
with 16 entries per root and recorded Dense keys and values.
[Fold128](llm-fundamentals/00223-fold-front/README.md) assigns 128
groups to each age band relative to the current query block. Those
boundaries move. Here a node always covers the same time interval.
The number of visible summaries can drop sharply at a merge, so
check recall just before and after it even with a fixed reader.

### What we implemented

The [Fold study](FOLD_STUDY.md#how-a-new-byte-enters-the-tree)
tested a variation that spreads those carries over time. At eight retired
blocks the visible groups are ABCD, EF, G and H. When I arrives, G and H
merge. When J arrives, EF and GH merge. This keeps more recent detail
and limits each arrival to one merge per layer. [F247](llm-fundamentals/00247-path-stream/README.md)
retains the children in the last layer for search. The other layers
can discard retired children. Repeated text keeps separate positions.

[F256](llm-fundamentals/00256-path-detail/README.md) tested saving
a quantized half-difference alongside the parent mean to recover either
child value. It matched all the original reader's paired decisions on
two frozen starts with 13.28% of the child value bytes. Keys remained
exact. These summaries are arithmetic means within one prompt. Whether
a learned writer can produce durable symbols across weight changes
and whether objects emerge in [video](#can-objects-emerge-from-a-tree-of-neighboring-patches)
are separate, open questions.

### What a query reads

Start with the recent window and the roots. Spend a
[bounded search budget](ATTENTION_BUDGETS.md#1-expand-one-query-until-the-answer-is-good-enough)
to replace promising parents with their children, down to exact
records if needed. Keep unopened siblings. Cover each position
exactly once, weighting each mean by its group size. A mean can
hide a rare detail. Measure whether search finds the right leaf
separately from whether the reader uses it correctly.

For fixed block size, width and merge cost, appending a block takes
O(1) amortized merges and O(log n) in the worst case. Retaining
originals and all nodes takes O(n) storage. Scoring the roots and
opening a fixed number of nodes per level across the whole forest
allows O(log n) work per query. An exhaustive read costs O(n).
Count the cost of fetching and projecting stored vectors too.

### What stays frozen

| Part | Starting policy | Remaining risk |
|---|---|---|
| Completed record | Store the interval, child links, summary and writer version. Detach it from later gradient updates. | Preserving the bytes cannot recover information lost at write time. |
| Writer | Start with a fixed averaging rule. A learned writer could later change slowly or use [versioned snapshots](#reading-old-memories-after-the-model-changes). | Even a fixed rule can receive changing hidden states. |
| Reader | Learn from predictions made using saved records. Compare saved keys and values with saved latent vectors projected by the current reader. | Reprojection costs work and the reader may still misunderstand the old latent space. |

A later writer could add a parent over compatible old children or
create an alternative description during idle time. Keep the original
and record which writer produced each view. A new interpretation may
use only evidence available at the time it is read.

### How much of this is RAG?

The overlap is retrieval from memory outside the learned weights.
[Original RAG](https://arxiv.org/abs/2005.11401) retrieves passages
from a document index for generation. [RAPTOR](https://arxiv.org/abs/2401.18059)
clusters text and retrieves from a tree of recursive summaries.
[Memorizing Transformers](https://arxiv.org/pdf/2203.08913) retrieve
earlier keys and values inside attention and discuss how old records
can become stale as training continues.

Our proposed tree groups a model's own history by time. Reading
the same compressed history for every query is hierarchical attention.
Choosing which details to reopen adds retrieval. The research question
is whether an updating reader can still **find and use a specific old
event** without rebuilding the archive.

A [separate future question](OPEN_QUESTIONS.md#can-rag-index-and-retrieve-a-growing-stream-in-on-log-n-total-work)
asks whether RAG could accumulate and query summary embeddings
within O(n log n) total work.

For example, suppose the record says “Lily hid the key.” After more
training, compare normal search, a supplied address for the same
frozen record, and the original text at that address. Change Lily
to Lucy in a matched record and require the answer to follow both
versions. If giving the address rescues the answer, investigate
routing. If only the original text helps, compare the old and current
readers on the same vector to distinguish drift from a poor write.

## Reading old memories after the model changes

**Future idea, 29 December 2026.** Each summary is a message from one
version of a model to another. If both encoder and decoder keep learning,
a good round trip on *new* tokens says little about records written months
earlier. Require the original record to remain readable after later updates.
For latent inputs also retain a check against stable external observations.
A changed representation could otherwise hide a broken reader.

One option is to snapshot the encoder and decoder for a branch when
writing a group of memories. Attach a version reference to the branch.
Share unchanged snapshots across records and keep a way to locate the
reader even if routing changes. New branches may evolve independently.
Retire a version only once its records are gone or a checked migration
has preserved details, order and downstream use. Charge retained weights,
version metadata and migration work to the memory budget.

### Keeping old summaries useful as the model learns

**Future research · 30 December 2026.** Separate the address, the stored
message and the model's interpretation. [F411](llm-fundamentals/00411-subword-pairpractice/README.md)
preserved old messages given their addresses. [F406](llm-fundamentals/00406-subword-keydrift/README.md)
shows how search can fail first.

* **Refresh a tree as its writer evolves.** Record the writer version.
  Sample old branches across ages and usage frequencies. When search,
  reconstruction or prediction degrades, first try rebuilding the index
  from the stored records. If the content itself needs migration, rebuild
  children before parents using original tokens where available. Keep
  old and new versions side by side until held queries confirm that rare
  details, order and access survive. Budget repairs per update, defer
  the rest to idle time, and keep a rollback path. Compare with no
  refresh and a complete rebuild. Track the oldest unrefreshed branch.
* **Keep a discrete summary ID and train its embedding.** Store the same
  ID sequence permanently. Update the lookup table and reader as new
  material arrives. A stable number can silently acquire a different
  meaning, especially when shared by many old records. Compare frozen,
  trainable and slowly updated rows at equal capacity. Log collisions,
  reuse, drift and unused IDs. Never silently reassign a live code.
  Cross old and new tables with old and new readers on the original
  bytes to locate where meaning was lost.

For both options, measure catastrophic forgetting by age and frequency
on unchanged old queries and newly phrased queries. First supply the
correct address to isolate reading, then require search. Track new
learning as well. Count reference examples, retained versions, bytes
moved, latency and any replay. Do not train on the evaluation panel.

### Could a small Transformer store a branch in its weights?

**Deferred, 29 December 2026.** Let the main model teach a small
Transformer to reconstruct an interval, in order, from its address
and positions. The saved weights and any residual codes could replace
the frozen summary. A related option shares the decoder across many
branches and stores only a small adapter or code per branch. Keep
the original token sequence as the reconstruction target. Check how
well the main model can actually use the reconstruction.

Count bytes for the weights, routing, version IDs and residuals, plus
the amortized cost of any shared decoder. Compare with both the raw
tokens and a fixed summary at matched fidelity. A tiny model per
interval can easily take more space than the interval itself. Exact
recovery of arbitrary tokens needs a fallback for missing information.

Two ways this can fail are drift and isolation. A decoder can forget
an old branch as it learns a new one. Two isolated learners can also
agree on a private code that looks random to the current main model.
Keep a fixed token vocabulary or reference reader, and separately check
original-token recovery, compatibility with the current reader and
downstream predictions after later updates. Test restoring a saved
reader before blaming the writer. No training scheduled.

### Protecting task specialists

The same idea extends to [reusable predictors](REUSABLE_PREDICTORS.md).
A mixture of experts could preserve a specialist as a read-only expert
or lower its update rate sharply. A learner might spawn a new expert for
a missing skill, check competence, then protect it and reuse it later.
Test both whether the expert still works when called and whether the
current router can find it. Compare frozen, slowly changing and fully
plastic readers on identical histories of different ages. Also measure
acquisition of new skills and growth in storage. This is deferred.

## What a different reader fixes

[F197](llm-fundamentals/00197-summary-readout/README.md) recovered
935/1,024 **big cat.** endings with a new positionwise reader, up
from 277 on the same report sample. The same change gave 344/1,024
for **new dog.**. Test a replacement reader against both the original
and the restored states before blaming the representation. Keep
editing deferred until every direct phrase qualifies.

## Adding another level

[F198](llm-fundamentals/00198-summary-recursive/README.md) compressed
eight first-level messages into a single root. Explicit order improved
recovered bytes from 24.46% to 67.37% relative to learned pooling without
positions, yet none of 4,096 groups of 64 bytes was intact. Keeping
all eight children recovered 99.50% of bytes and 76.44% of whole
groups. Use a root as a candidate index and test opening detail.

## From subwords to summary vectors

**30 December · [Subword tree results](SUBWORD_STUDY.md).**
[F257](llm-fundamentals/00257-subword-corpus/README.md) trained
a reversible 10,000-piece tokenizer. The [dense subword
reader](llm-fundamentals/00258-subword-dense/README.md) passed
the earlier-name test. We included two summary request rows
and a 4,096-entry internal vocabulary in the tied table. A text
prediction only scores the 10,000 text rows.

**What the two extra inputs do.** Append two learned request vectors
to a completed block. Reuse the same pair in every block. Each
output at a request position is already a vector dependent on
the preceding text. One can save that vector directly or use
it to select an entry in a dictionary. The latter choice costs
12 bits per stored index when the dictionary has 4,096 entries.
In both cases the final target is the original sequence of subwords.

[F259](llm-fundamentals/00259-subword-slots/README.md) found
that the first request carried the second half of an eight-ID
span. Replacing it with a message from an unrelated passage
mostly spared the first half. Averaging contextual outputs by
ordered half worked just as well here and [better across
levels](llm-fundamentals/00263-subword-recursion/README.md).
A request does not come with a predefined meaning.

**Still open.** The earlier proposal used four requests per
32 subwords and a jointly trained continuation objective.
Test such a model with the original block and KV cache hidden
from the reader. Include four ordered means, shuffled summaries,
a matched exact suffix, and actual stored bytes and read cost.
[F293](llm-fundamentals/00293-subword-prefix/README.md)'s frozen
language model with a prefix adapter missed every Mean name
intervention. It did better after unpacking to text first.
[AutoCompressors](https://arxiv.org/abs/2305.14788) use summary
vectors for later prediction. [ICAE](https://arxiv.org/abs/2307.06945)
uses reconstruction and continuation. For a tree, keep child addresses
so a later query can still recover exact details. Disable that access
when testing what the summaries carry by themselves.

If the goal is a reusable alphabet, a separate step can replace each
output vector with the index of its nearest learned prototype, as in
[vector quantization](https://arxiv.org/abs/1711.00937). The number of
slots controls how many symbols describe each block. The codebook size
controls how many distinct symbols each slot can choose from.

## Can the main model learn a vocabulary for its own tree?

**Partly tested on 30 December.** One Transformer did learn
to merge and expand vector messages through several levels.
The [hard vocabulary](llm-fundamentals/00272-subword-categorical/README.md)
lost most of the details even when root packets differed.
[Short search addresses](llm-fundamentals/00312-subword-widerate/README.md)
helped retrieve related words through vector similarity.
Identical codes alone gave little signal. Preserve this distinction
when testing for an emergent vocabulary or grounding one in images.
[Keeping old recordings readable](llm-fundamentals/00322-subword-backread/README.md)
also proved possible across one change with a frozen writer.

**Original proposal · 29 December 2026.** Let the main
Transformer both write a parent token from its ordered children
and expand a parent into those children. Repeat the same operation
down the tree until the last expansion emits ordinary tokens.
Train on local expansions at every level and on complete rollouts.
Use both next-token prediction and child reconstruction so a code
has to help the reader and retain information about its source.

```text
                parent
              ↙        ↘
       left summary    right summary
          ↙    ↘          ↙    ↘
         t0    t1        t2    t3
```

Build on the [subword baseline](#from-subwords-to-summary-vectors).
Compare at matched source bytes and storage bits.

Compare a reserved vocabulary of summary IDs, reuse of ordinary
token IDs with a depth marker, and several IDs per node. Give the
reader child order. Try a time feature separately. Keep the original
children in the archive so a prediction can be checked or an exact
detail fetched. During reconstruction hide the archive, source KV
cache and target children. Score a single expansion with the right
parent and an entire descent using only the root and generated
children. Errors can compound even when an individual step looks good.

One ID with 256 choices carries at most 8 bits. Two unrestricted
bytes have 65,536 possible ordered pairs. Exact expansion from one
such ID alone cannot cover all of them. Measure actual bits stored,
exact spans and rare details as well as average prediction loss.
Include position and time in that budget if they encode content.
Shuffle parent IDs at fixed depth and time and test time alone to
detect an address shortcut. Check for collapsed codes with identical
children predicted everywhere. Recheck old records after training.

**Semantic grouping is a separate hypothesis.** For example, do
zebras in different settings acquire related codes, and do zebras
and horses in the same field stay distinguishable? For text, start
with paraphrases of an event, then reverse who did what while
keeping the words similar. Compare code reuse and nearest neighbors
against word overlap, position and random codes on held-out events.
Swap one child across stories and check whether only the corresponding
answer changes. Compare pure reconstruction to an additional
[JEPA-style prediction of a hidden representation](MASKED_PREDICTION.md).
Clustering, reconstruction and useful compositional symbols are
three different outcomes. [F198](llm-fundamentals/00198-summary-recursive/README.md)
tested continuous recursive compression, leaving this discrete,
shared-model question open.

## Can objects emerge from a tree of neighboring patches?

**User proposal · 29 December 2026 · future visual work.** Give
each summary a spatial footprint as well as a time interval. A
sequence that reads whole rows can place the right edge of one
row next to the left edge of the next. A cat's ear may be closer
to its eye in the picture than to most tokens in that sequence.
Let the tree summarize what is close in the picture first.

Start with the same patch encoder on every frame. For example, a
64 × 64 frame with 8 × 8 pixel patches gives an 8 × 8 grid of leaves.
Group each 2 × 2 neighborhood into one parent. Repeat to get 16
region tokens, four larger regions and one scene token. Keep child
links, position and order so the reader can inspect a paw or a
small object. A binary version can alternate horizontal and
vertical merges. Compare spatial grouping within frames followed
by temporal grouping to combining nearby patches across frames.
Include moving objects that cross patch and parent boundaries.

### Three questions to answer separately

1. **Does the tree discover an object?** Train without names,
   captions or object masks. After training, identify which nodes
   or small sets of nodes respond to the same animal under
   translation, occlusion and changes of background. Move just
   that animal to a different region. Check that its evidence
   moves with it. Compare localization against the best possible
   region at each level and against an untrained tree. A fixed
   box containing a cat by chance is weak evidence.
2. **Do cats group with cats and dogs with dogs?** This is the
   primary grouping criterion. Freeze the tree before using any
   labels. For each unseen cat, measure the fraction of its five
   nearest summaries that show other cats. Report the same score
   separately for dogs. Exclude the same animal, clip and nearby
   frames. Use a balanced gallery of different animals and other
   objects, including cats and dogs on the same background and
   distractors matched for color or texture. Compare each tree
   level against the input encoder, an untrained tree and shuffled
   labels. Plot examples of the nearest neighbors. There is no
   requirement on where the cat group lies relative to the dog
   group or to any other group.
3. **Does the summary describe the scene?** Compare a dog chasing
   a cat with a cat chasing a dog. Hide the leaves and ask a
   fixed reader which animal did what, where and in what order.
   Then reopen a selected branch. Swap only that branch and
   check which answers change. Test an English description
   separately after [language alignment](#translating-an-emergent-vocabulary-into-english).

Use the same images, patches, model size, number of summaries,
read budget and training steps. Change grouping first. Compare
consecutive raster-order groups, 2 × 2 spatial groups and fixed
shuffled groups. Then compare reconstruction with
[JEPA-style prediction of hidden patch representations](MASKED_PREDICTION.md#pixels-representations-and-sorting)
at fixed grouping. Independently diagnose representation collapse,
loss of small details and information already supplied by the
encoder. Treat category structure as a result to measure.

## Translating an emergent vocabulary into English

**User proposal · 29 December 2026 · for later.** Imagine a recurring
video code X appears when a cat crouches, jumps or sleeps. Give
the learner a few translations such as X ↔ *cat*. Can it learn
the remaining translations from separate streams of English and
visual experience? Could it eventually describe a new scene and
follow an English instruction? A stronger variant gives it only
unpaired English and video, with no explicit translations at all.
Allow several codes per concept and several words per event.

### A mechanism worth testing

Learn regularities in each stream. Use the few known correspondences
to align the relationships among concepts. If X follows a mouse
and sleeps on a mat, the model can compare those contexts with the
contexts of English words. Accept tentative new pairs only when
both directions agree. Generate tentative translations of real
examples in each direction, train the reverse mapping to recover
the original and refresh the proposals as the models improve.
Compare with simply continuing next-token learning independently.
The tentative translations provide a learning signal between the
two streams even when no new human translations arrive.

There is evidence for parts of this idea in text.
[Artetxe et al. (2017)](https://aclanthology.org/P17-1042/)
expanded bilingual word mappings from as few as 25 seed words.
That result concerns word embeddings. For sentences,
[Artetxe et al. (2018)](https://arxiv.org/abs/1710.11041)
used a shared representation, denoising and back-translation.
[Marchisio et al. (2020)](https://aclanthology.org/2020.wmt-1.68/)
found large losses when the two corpora covered different domains.
For vision, [Feng et al. (2019)](https://openaccess.thecvf.com/content_CVPR_2019/papers/Feng_Unsupervised_Image_Captioning_CVPR_2019_paper.pdf)
used separate captions and images with an existing visual concept
detector. Count that detector as prior knowledge of visual meanings.

### How to tell whether the model learned the meaning

1. Start with two tiny languages describing similar events in
   independently sampled orders. Hide all paired sentences. Compare
   zero, a few correct, shuffled and complete word mappings. After
   initialization supply only separate text streams. Score new
   translations in both directions, excluding the seed pairs.
2. Repeat with two natural languages, then replace one language
   with frozen visual summaries. Distinguish a list of English
   words from English sentences, which also convey relationships.
   Hold out captions, instruction pairs and concept labels for
   scoring. Exclude a shared clock, matching order, filenames,
   object detectors with English labels and pretrained cross-modal
   features from the strictly unpaired condition.
3. Test unfamiliar combinations and minimal changes. Swap *cat*
   and *dog* in otherwise identical scenes. Reverse who chases whom.
   Ask for the matching clip, a description and an action. Check
   that one changed detail survives translation. Repeat after both
   vocabularies have continued learning.

A perfect round trip can preserve a wrong dictionary. If cats and
dogs have interchangeable contexts, consistently swapping the two
names gives the same unpaired evidence. A bare word list cannot
resolve that symmetry. Compare against a deliberately symmetric
world, then add one grounding example or a shared event and see
which ambiguity disappears. Report fluent English, correct
grounding and useful interaction separately.

## Which information changes the answer?

[F200](llm-fundamentals/00200-summary-history/README.md) crossed
older and recent layer-two states for 128 paired stories. Old raw
memory controlled both complete name choices under both recent
contexts 94 times. Keeping eight child messages per interval gave
64. Ordered roots gave zero. Add the four exact states starting at
the known first mention and the count jumps to 92. A random span
gave zero. The practical question is how a reader can find which
detail to open without access to the known position.

## A separate Transformer at each time scale

**Future idea from the user · 29 December 2026.** Give each level of
the memory tree its own predictor. A higher-level Transformer reads
a sequence of summaries and learns what follows on that scale.
In the first test keep those streams separate. An upper predictor
cannot inspect raw leaves, cached lower-layer attention, or the
lower model's next-token predictions.

| Level | Input visible to its Transformer | Example with groups of eight | Prediction |
|---|---|---|---|
| L0 | Original leaves | Every token or frame code | Next leaf |
| L1 | Summaries of completed L0 groups | Once every 8 leaves | Next short interval |
| L2 | Summaries of completed L1 groups | Once every 64 leaves | Next longer episode |
| L3 | Summaries of completed L2 groups | Once every 512 leaves | Next phase of the sequence |

The group size is illustrative. At a fixed window of 128 inputs, L2
could consider 8,192 leaves of history while seeing only 128 messages.
It can update once per completed interval. Total computation includes
writing the summaries and running each predictor. A dense L0 with
unlimited context would still have quadratic cost.

The motivation is that **the next event can be predictable even when
the exact details are lost**. A cursor agent might anticipate a click
and a new board after reaching a goal without knowing the brightness of
each command lamp. A story reader might anticipate a character's
return without knowing the next sentence.
[F198](llm-fundamentals/00198-summary-recursive/README.md) measured
reconstruction. [F200](llm-fundamentals/00200-summary-history/README.md)
asked whether old detail guided a leaf-level choice. Neither trained
a predictor on the coarser stream itself.

### How to test it later

* Begin with fixed writers and a sequence whose slow pattern and
  fast details vary independently. Check that a completed summary
  still identifies its event. Withhold combinations and randomize
  incidental detail. Use identical recent leaves before two different
  outcomes that depend on the earlier sequence.
* Ask each predictor for the **next** summary at its own level.
  Supply the target only after that interval closes. Also score a
  common external outcome such as the next event type or order.
  Low error on a constant summary could otherwise look like success.
* Compare with repeating the last summary, shuffling the older
  summaries, and an L0 predictor at matched compute. Record the
  history each sees and charge for writers, readers, storage and
  update frequencies. Measure event prediction and detail separately.
* If a coarse predictor learns useful structure, try passing its
  expectation down as context or a request for more detail. Disable
  feedback and shuffle its timing as controls in that second test.

For continual learning, pair the stream with the
[version of its writer and reader](#reading-old-memories-after-the-model-changes).
Check whether a later L2 predictor still understands old L1 summaries.
A working historical decoder alone cannot guarantee that the current
higher-level predictor understands the old vocabulary.

### Generation and cooperation between levels

**Future extension from the user · 29 December 2026.** The hierarchy
could also serve as a generative encoder and decoder. On the way up,
each level extracts information worth carrying into a broader view.
On the way down, each level expands that view into several more
specific tokens. Keep two ways of doing this open.

* **Coarse-to-fine generation.** L2 generates a rough scene, sequence
  of events or story outline. L1 fills in objects, motion or short
  passages consistent with that plan. L0 makes the picture crisp or
  chooses the exact words. For example, L2 could predict a ball
  changing direction, L1 could place the bounce in space and time,
  and L0 could render the edge of the ball in individual frames.
  Keep the distinction between recovering an observed detail and
  inventing a plausible one. Several sharp completions can share
  the same coarse description.
* **Parallel refinement.** Keep predictors at several scales active
  together. Each looks for important details at its own scale and
  passes selected evidence or requests to its neighbors. A broad
  motion prediction could tell L0 where to look. A small obstacle
  detected by L0 could change L2's expectation of the whole route.
  Allow the higher-level prediction to be revised. One possible
  schedule is to exchange messages from the previous round, update
  each level in parallel, then repeat within a fixed work budget.

When testing later, compare a single downward pass with parallel
exchange at equal total work. Remove each direction of communication
separately and shuffle the messages in time. Include a small cue
that should change the global outcome and an ambiguous local detail
that only the broader context resolves. Score global consistency,
fine detail and the effect of each exchange. In prediction tests,
never send evidence from the future into an earlier decision.

### Fixed time and event time

A **fixed clock** closes one message every eight frames or tokens.
An **event clock** closes one when something meaningful changes,
such as a bounce, a click, or a speaker change. In a quiet scene
L0 could keep observing while L1 updates rarely. A burst of action
could produce several messages in rapid succession. L2 might track
an entire attempt even when its duration varies.

An event-based message needs its start, duration and order. Long
silence can itself carry information. Include a periodic heartbeat
or an elapsed-time input, and use only evidence available so far
to decide that an event ended. Test the same event at several speeds
and insert pauses. Compare fixed and event boundaries at the same
average rate and count peak demand during bursts. Score **what**
happens next separately from **when**. A useful L2 prediction might
remain the same across speeds even when L0 must change every frame.

### Can the prompt select the right four positions?

[F204](llm-fundamentals/00204-summary-query/README.md) isolated the
address problem. Before seeing the answer, rank old spans by an
increase in the reader's attention. Four selected states restored
16/128 strict pairs, versus 92 at known locations. At 64 states
the first page gave 87 versus the query's 40. The first page
contained 120 of 128 earlier names. Include both position controls
and a test with a later source. The exact archive remains stored.

### Which level should choose the address?

[F218](llm-fundamentals/00218-summary-detail/README.md) asked
the eight child messages to select four old states, then rebuilt
the same root-based answer as F204. This gave 26 strict wins
versus 16 with the root and nine with transferred addresses.
A raw scan also gave 26. Extra index storage was 28,032 bytes
on average. The correct address delivered 92 wins. Test several
spans against one larger window and an opening-position control.

### Several short reads can beat a contiguous one

[F222](llm-fundamentals/00222-summary-budget/README.md) fixed
the answering path and varied only the positions reopened. The
best four disjoint spans by rising attention recovered 67 strict
old names versus 29 in one 16-position span, 26 with transferred
addresses and 23 with the first 16. Eight spans got 77, clearing
both practical thresholds. Sixteen spans reached 81 but opening
the first page alone got 87. Most names occurred on that page.
The useful next test is to randomize the earlier location and
price selection as well as the exact positions read.

## Can a draft guide the next memory search?

**Future idea · 30 December 2026 · Untested.** Train the reader to
expand its own context as it revises a tentative continuation. The
important question is whether a clue found on one pass helps it ask
a better question on the next. Keep the [current retrieval comparisons](RECSA_STUDY.md#what-to-do-next)
first.

Suppose a passage ends with “Lily and …” and several stories feature
Lily. The reader recognizes her but is uncertain about her companion.
A search by writing style and events might recover a passage about a
lost kite. That passage gives the reader a time and a new search cue.
It can follow the chronological tree back to the start of that story
two days earlier, check who brought the kite, then revise the draft.
If the archive has only token positions, follow their order without
assuming a wall-clock date.

Let the reader learn which detail is missing, which tree to consult
next and when to stop. Keep the draft separate from retrieved evidence
so a guessed name cannot become its own source. Train against the
actual continuation, rewarding improvement per unit of search and
reading work. A useful revision could happen entirely in hidden states.

For a first test, give several stories the same character and style.
Put the identifying event in one passage and the companion's name in
another. At equal cost compare adaptive searches with one wider search
and two searches chosen before either result arrives. Shuffle the first
clue to check whether it really guides the second lookup. Count correct
revisions and cases where extra searching spoils a good draft, including
when the archive lacks the answer.
