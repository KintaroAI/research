# Learning similar summaries for similar passages

**Literature review and proposal · 2 January 2027** · [The memory tree](LEARNED_SUMMARIES.md) · [Previous experiments](MEMORY_SIX_HOURS.md)

Write a passage once, before knowing the question. Keep one or a few
continuous vectors and pointers to the ordered children. Repeat the same
merge on those vectors. Can the system recognize an event across
different descriptions and still find a single occurrence deep in a tree?

**Current goal** · [Expand one level at a time](#expand-one-level-at-a-time).
Recover useful intermediate summaries as well as the final passage.

## One passage, several kinds of summary

**Proposed classification.** Give each kind a question it should
answer and a change it should notice. For example, take the passage
“Ben lent Sue a red pen. Sue signed a card and returned the pen to Ben.”

| Kind | Question for this passage | Test of usefulness |
|---|---|---|
| Event and roles | Who lent the pen to whom? | Given the summary, recover lender, object and borrower across paraphrases. Swap the roles and require both answers to change. |
| Topic | What is this about? | Group stories about borrowing and returning things even when the people and objects change. |
| Wording | Did the writer say “lent” or “gave”? | Recover exact words, names and numbers from the saved vectors alone. |
| State change | Who held the pen after each action? | Answer Sue after the loan and Ben after the return. Delete the return and the final answer must change. |
| Association | Which other passage tends to occur with this one? | Find a recurring companion across interruptions. Shuffle the pairings while preserving topics and frequencies. |
| Containment | Which chapter includes the red pen? | Keep the correct branch open when one rare mention competes with many unrelated events. |
| Prediction | Just after the loan, which event is likely next? | Rank plausible future summaries using only the prefix. Compare with the same history shuffled and with the last event alone. |

The same reversal of lender and borrower can be harmless for topic
and fatal for event identity. A passage can belong in the same search
results as another without describing the same event. Measure one
kind at a time, starting with **event and roles**. The other rows
are candidates for later work.

Keep three choices independent.

* **Purpose** determines the test in the table.
* **Mechanism** determines how we generate and train the vectors.
  For example, compare ordered pooling with learned request positions,
  or contrastive training with a masked prediction objective. Change
  one choice per comparison.
* **Capacity** determines how many vectors and bytes a kind gets.
  Two vectors can jointly describe one event. Their positions alone
  do not assign one to the topic and the other to the roles.

## When to keep a summary

**Keep a summary that reliably passes its own test even if using it
alone makes tree retrieval worse.** Record three outcomes separately.

| Question | How to test it | What the result decides |
|---|---|---|
| What information survives? | Supply the correct node directly. Run the test for its kind using only its saved vectors. Repeat by depth on held-out examples. | Which summaries to retain and where they work. |
| Can this kind find a source on its own? | Search the tree at a fixed budget. Compare with averaging and record the first wrong branch. | Whether to use this particular search method alone. |
| Does it help other kinds? | Compare the combined tree with and without each kind on the same cases. Measure retrieval and answers separately. | Which kinds help the combined system and at what cost. |

Before fitting, set the reliability threshold, required subgroups and
controls for each kind. Preserve qualifying checkpoints, readouts and
test cases for combination trials. If only the leaves pass, retain
the leaf representation and investigate the merge. If a result is
uncertain, record that separately. For containment, the local test
is whether a supplied parent signals that a cue occurs below it.
End-to-end search also depends on all earlier branch choices.

For example, a topic summary could select a chapter while an event
summary disambiguates two transfers within it. Neither may retrieve
the right passage reliably alone. This is a hypothesis to test.

## Child summaries form the next passage

**User proposal.** Every encoder reads the same passage and writes its
own kind of summary. Concatenate the complete summaries of consecutive
children in source order. That sequence is itself a passage for **every**
encoder at the next level. Keep one tree of source spans and child
pointers.

```text
First passage   [A B C D] → encoders A, B, C → [E1 T1 St1]
Second passage  [E F G H] → encoders A, B, C → [E2 T2 St2]

Parent input    [E1 T1 St1 | E2 T2 St2]
                   ├─ encoder A reads all six → E11   (event)
                   ├─ encoder B reads all six → T11   (topic)
                   └─ encoder C reads all six → St11  (state)

Parent output   [E11 T11 St11]
Next input      [E11 T11 St11 | E12 T12 St12] → same three encoders → …
```

The bar marks a child boundary. Each symbol can stand for one or more
vectors. All three outputs at a level can be computed in parallel.
For example, if the second passage says “She gave it back,” the
event encoder can use the first child's state to identify who held
the pen. The state encoder can use the return event to update who
holds it now. No encoder needs another encoder's unfinished output
at the same level.

Study one kind at a time. Once two kinds qualify, compare each alone,
both available only at search time, and both available at every merge
and at search time. This separates better search from better parent
summaries. Match total storage and search work with a larger single-kind
control. Keep the same source spans, queries and read budget.

Remove one kind before merging and rebuild affected ancestors. Removing
it only at lookup can leave its information in the other parent vectors.
Also shuffle that kind between similar passages at fixed input shape
to test whether the correct pairing matters. Report gains and losses
by query, including cases both single kinds missed. Count the cost
of every writer, stored vector and lookup.

## Overlap at every level

**Design decision, 2 January 2027.** Use overlapping blocks by default for the input and again when summarizing summaries. Keep disjoint blocks as a control. Overlap applies to whole children, so a shared child's event, topic and other summaries stay together. An example with four children per parent and a step of two looks like this.

```text
S0 S1 S2 S3          → P0
      S2 S3 S4 S5    → P1
            S4 S5 …  → P2

P0 P1 P2 P3          → G0
      P2 P3 P4 P5    → G1
```

Share child references. Reusing a node does not create independent evidence or a second event. Preserve original occurrence identity for scoring, and budget any metadata used by the reader. With bounded width and step greater than one at upper levels the number of nodes decreases geometrically. Visit each shared node once during construction. A search can still revisit shared descendants unless it tracks them. When withholding a span, mask every overlapping copy and parent that could reveal it.

The [frozen event writer](llm-fundamentals/dev/event_memory/record.py) remains the [F674](llm-fundamentals/00674-event-confirm/README.md) reference. [F675](llm-fundamentals/00675-event-windows/README.md) verified that changing upper overlap alone preserves its maximum. Text overlap changes which events are available. Measure both effects separately before choosing a stride. The best stride can differ by level and type.

[F676](llm-fundamentals/00676-event-duo/README.md) identified a failure specific to retaining more than one event. In the two-slot reference, carry each candidate’s three selected token positions in source coordinates. At each level take the strongest record for each distinct position triple, then keep the best two. Equal words appearing later are a new occurrence. A shared child reached twice is the same evidence. The [implementation](llm-fundamentals/dev/event_memory/pair_record.py) keeps references into immutable storage. If the stream can rewind or branch, include a stable stream and version identifier as well. That extension remains a proposal.

[F677](llm-fundamentals/00677-event-spacing/README.md) tested longer and shorter clauses. Check coverage of each required role span, whether a faithful proposal was generated, and retention after ranking. More overlapping views can introduce higher scoring errors assembled across clauses. For ten-piece sentences, 57 windows and 15 chosen using punctuation both generated every required proposal. Only 38.74% and 91.49% of the respective final pairs survived. The latter still failed the per-stream threshold. A leaf that can only copy a complete event cannot handle a role span wider than itself.

## Expand one level at a time

**Design decision · 2 January 2027.** Each parent reconstructs its immediate
children in order. Only a leaf decodes to source tokens. Starting from the
saved parent alone, the complete path is **S4 → S1, S2, S3 → ABCDEFGH**.
Here S4 names the parent. A through H denote consecutive source positions.

```text
Write   ABCD → S1       CDEF → S2       EFGH → S3
                     [S1 S2 S3] → S4

Read                  S4
                       ↓
              [Ŝ1     Ŝ2     Ŝ3]
                ↓      ↓      ↓
              ABCD   CDEF   EFGH
                       ↓
                    ABCDEFGH
```

The hats mark reconstructed messages. The decoder reads the serialized S4,
its level and the fixed layout. It cannot follow pointers to originals,
read cached children or use a second route straight to the text. It can
stop after expansion and operate on any child. At greater depth repeat
this rule until the requested level is reached.

### Three training objectives

1. **Reconstruction.** Train each expansion against the original ordered
   child messages. Start with a frozen child encoder and reader so the targets
   are stable. Use a target per slot for continuous vectors or per symbol for
   discrete codes. Train token reconstruction at the leaves. Evaluate a full
   descent using only predicted children.
2. **Overlap consistency.** Compare decoded predictions for C and D from
   Ŝ1 and Ŝ2, then E and F from Ŝ2 and Ŝ3. Higher up, compare reconstructions
   of the same child at the same source address. Keep distinct whole summaries
   free to carry different meanings. Measure each prediction against its
   reference before resolving disagreements. For the final text, average the
   two token distributions at each shared position and count it once.
3. **Partial recovery.** In a separate training condition mask a child
   before writing the parent. Keep the clean parent and its other copies
   inaccessible. With S2 missing, S1 and S3 cover every position. Require a
   usable reconstructed S2 as well as the stitched text. With S1 missing,
   A and B have no observed copy. Report guesses for them separately from
   recovery of C through H. This tests redundancy. A prediction test of
   entirely unseen content must also remove every overlapping view of it.

### Can the recovered middle child still do its job?

For an illustrative eight-word passage, use “Today Ben gave Sue a book after
lunch”. S2 sees “gave Sue a book”. Only this window contains both the
recipient and the item. Probe Ŝ2 alone for **who received what**, changing
the recipient and item independently. A second test replaces Ŝ2 with one
from a different example while leaving Ŝ1 and Ŝ3 intact. A reader that ignores
the middle can still recover every word from the two outer windows.

**Proposed first comparison.** Reuse the expansion idea in
[F263](llm-fundamentals/00263-subword-recursion/README.md), which restored
two disjoint children. Use three overlapping children and fix their
representations before training the parent. Compare reconstruction alone,
then add overlap consistency, then add child masking on matched examples.
Verify the original messages and a deliberately swapped child first.
Report each slot, the whole ordered triple, overlap disagreements, exact
passages, and the gap between the same frozen reader on original and
restored summaries. Test the middle by itself even on perfectly decoded
passages. Track payload bytes as well as sequence length.

[F371](llm-fundamentals/00371-subword-longpieces/README.md) recovered
99.993% of subwords, yet story ordering fell from 56.23% with original
children to 34.30% with expanded children. [F335](llm-fundamentals/00335-subword-multistep/README.md)
also increased similarity to wrong siblings. Neither text accuracy nor
vector similarity alone establishes preservation of meaning. The
[F674](llm-fundamentals/00674-event-confirm/README.md) event selector
remains useful for its own task. Selecting one winner discards the other
children, so this test needs a reconstructive parent.

## Sharing the encoder across levels

Within one kind, start with **one set of Transformer weights** for
both raw text and summaries. The inputs enter differently. In the
[F263 writer](llm-fundamentals/00263-subword-recursion/README.md),
[leaves](llm-fundamentals/dev/subword_codec.py) look up subword
embeddings. [Parents](llm-fundamentals/dev/subword_tree.py) already
have continuous vectors. They scale the ordered child vectors and
include a level embedding. Both call the same Transformer. The
[E5 experiments](llm-fundamentals/00619-e5-routing/README.md) used
a separate frozen passage encoder and a learned merger or averaging.

Sharing weights across levels is independent of sharing inputs across
kinds. Let `S(X)` collect all encoder outputs for passage X in a fixed
order. Compare the event component of `S(A B C D)` with the event
component of `S([S(A B), S(C D)])`. Both describe **the same ordered
span**. The direct encoder must be able to read the whole span.
F263 fixes the leaf length at eight subwords. Until that
path is available, test semantic ranking separately at each depth.
Only consider a separate merger if a controlled comparison shows
that sharing harms transfer. Keep the original leaf controls.

## Merging, predicting and searching

Use a subscript for time and a span for a parent. Let each S denote
the whole summary of one passage, which can contain multiple vectors.

```text
Observed children       S₁, S₂, S₃         → encoder   → S₄ (parent)
Saved parent            S₄                 → decoder   → Ŝ₁, Ŝ₂, Ŝ₃
Hidden middle passage   S₁, [gap], S₃     → predictor → estimate of S₂
Next passage            S₁, S₂, S₃         → predictor → estimate of next sibling
Longer forecast         S₁, horizon = 3    → predictor → estimate of S₄
Later search            cue, S[1..3]       → score     → open or skip
```

The parent describes what we observed. A JEPA-style predictor tries
to match the representation of something withheld. The target could
be a missing neighbor, as in [F327](llm-fundamentals/00327-subword-sibling/README.md),
or a later passage. For a forecast, the true target becomes available
only when the stream reaches it. Exclude any ancestor that already
contains the target from the predictor inputs. Keep predictions
separate from observed records.

## What should count as similar?

Here is a real failure from [F260](llm-fundamentals/00260-subword-events/README.md).
The query was **Then Ben handed the pen to Sue.**

| Candidate | What changed | Measured cosine |
|---|---|---:|
| Then Sue got the pen from Ben. | Wording | 0.5815 |
| Then Ben got the pen from Sue. | Who got the pen | **0.7030** |

The decoder restored all 4,216 clauses exactly. The search key preferred
the wrong answer every time the correct description put the names in
the opposite order. Both candidates are good matches for *a story
about Ben, Sue and a pen*. Only one matches the transfer.

There are two different comparisons to learn.

* **Equivalence.** Two accounts of the same transfer should rank above
  an otherwise identical account with the direction reversed.
* **Containment.** A chapter that mentions the transfer should survive
  search for that event. Making its vector identical to every event
  inside it would also pull unrelated events toward one another.
  Teach it to beat competing branches for this particular cue.

## What repeated exposure can teach

An unchanged deterministic encoder already gives the same vector for
the same input. Perfect agreement alone also admits one constant vector
for every passage. The training signal comes from what varies between
the views and from which alternatives the model must distinguish.

| Method | What the model practices | Use in our tree |
|---|---|---|
| [SimCSE](https://aclanthology.org/2021.emnlp-main.552/) and [Contriever](https://arxiv.org/pdf/2112.09118) | Match two dropout passes or two sampled spans of one document against other examples. | Cheap training on a raw stream. Two crops can share a topic while disagreeing on a fact. Group known duplicates so they do not become false negatives. |
| [RetroMAE](https://aclanthology.org/2022.emnlp-main.35/) and [ICAE](https://arxiv.org/abs/2307.06945) | Recover masked text through an embedding, or reconstruct and continue from a few memory slots. | A bottleneck for content. Check whether a decoder can guess from its visible input alone. Test semantic ranking separately. |
| [I-JEPA](https://arxiv.org/abs/2301.08243), [data2vec](https://arxiv.org/pdf/2202.03555) and [NextLevelBERT](https://arxiv.org/pdf/2402.17682) | Predict representations of hidden input. NextLevelBERT uses frozen chunk embeddings as targets. | Hide a whole clause or child. The visible encoder must never see its parent or another overlapping copy. Test a misplaced target and imitation of the visible span. |
| [Unfolding recursive autoencoders](https://proceedings.neurips.cc/paper/2011/hash/3335881e06d4d23091389226225e17c7-Abstract.html) and [Compressor-Retriever](https://arxiv.org/html/2409.01495v1) | Decode down a tree, or recursively compress groups of hidden states into new memory states. | Reuse one merge across levels. Test original descendants and an additional depth. Neither paper establishes accurate root-only semantic search at arbitrary depth. |
| [RAPTOR](https://arxiv.org/abs/2401.18059) and [H²MT](https://arxiv.org/html/2605.24930v1) | RAPTOR recursively summarizes clusters in text. H²MT trains branch choices along evidence paths and also reads node text. | Useful references when source text is available. Give our recursive parent only its children and disclose any richer training targets. |

There is a useful warning in [NextLevelBERT, table 2](https://arxiv.org/pdf/2402.17682#page=5).
At 256-token chunks with MiniLM, contextualizing chunk embeddings raised
BookSum hit rate at ten from 78.49% to 85.57%. QuALITY question answering
was 31.23% against 31.89% for averaging. Success on broad similarity leaves
fine details unresolved.

## First test with one kind of summary

See [event summaries](EVENT_SUMMARIES.md) for F668–F674. [F674](llm-fundamentals/00674-event-confirm/README.md) confirmed a 12-byte extractive record for one aligned transfer using both E5 and TinyStories features. The fixed merge keeps one child intact. The original vector proposal below remains a separate design.

### Original vector proposal

Start with the existing [subword tree](llm-fundamentals/dev/subword_tree.py)
and [contrastive objective](llm-fundamentals/dev/align_objectives.py).
Use the same tokenizer, ordered children, vector width and checkpoint
across conditions. E5 remains an external retrieval reference.

```text
8 subwords A → encoder → [a1 a2] ┐
                                  ├→ merge → [ab1 ab2] ┐
8 subwords B → encoder → [b1 b2] ┘                     │
                                                        ├→ same merge → [abcd1 abcd2]
8 subwords C → encoder → [c1 c2] ┐                     │
                                  ├→ merge → [cd1 cd2] ┘
8 subwords D → encoder → [d1 d2] ┘
```

In this single-kind test each node emits two 256-dimensional vectors.
Together they describe one event. A small projection of both
produces a normalized 128-dimensional search key. The projection can
discard wording while the full pair still supports reconstruction.
The next merge consumes the full pair from each child. The key alone
does not have to carry everything. Store the originals for exact reads
and disable that path when evaluating what the summary itself knows.

For a first pass, pool the contextual outputs for each ordered half.
[F263](llm-fundamentals/00263-subword-recursion/README.md) restored
98.28% of individual subwords from a 64-subword root this way, compared
with 95.38% using two learned request positions. Only 1,023 of 2,048
passages were fully intact even in the better condition. These are
reconstruction results. Measure the search keys from both if a later
comparison changes how the two outputs are formed.

At FP16 a pair takes 1,024 bytes and a cached key another 256 bytes.
This reduces positions for a reader. Raw text or token IDs may take
far fewer bytes. Report both, along with pointers and model size.

## First comparison and possible follow-ups

1. **Teach equivalence.** Keep the same reconstruction objective. Train
   a key to choose the matching account over distractors using cosine
   scores and cross entropy. Compare two noisy views of the same
   passage with two different descriptions of the same event. Keep the
   alternatives, token budget and updates matched. Include the reversed
   event in both conditions. The latter condition uses extra supervision.
   Report it separately from learning on raw text.
2. **Test the same event at greater depth.** Embed it in a longer passage.
   Change its wording in the positive, reverse it in the negative and
   keep all surrounding sentences identical across candidates. Vary the
   event's position. Compare training only at leaves with distributing
   the same number of comparisons across leaves and parents. Then test
   agreement across different legal cuts of the same ordered text.
   Keep time order fixed. A new cut must preserve every source token.
3. **Later, test containment on its own.** Ask about one randomly selected
   descendant using an independently worded cue. At each branch rank
   the child containing that event above a sibling with a confusable
   event. Sample rare and common details separately. Compare against
   averages of original child keys, the [F619](llm-fundamentals/00619-e5-routing/README.md)
   ranking objective and exhaustive leaf scoring. Score repeated true
   occurrences as multiple valid paths. Never provide the cue at write time.
4. **Test masked prediction separately.** From visible neighbors predict
   the hidden child's representation with a separate predictor. Hide
   every summary of that child when testing prediction from neighbors.
   Normalize targets from a frozen encoder or a slowly updated teacher.
   Compare the same number of updates with and without this loss.
   Multiple continuations can be plausible. A point prediction may average
   them, a risk explored in [this text JEPA study](https://arxiv.org/abs/2607.23531).

For query key `q`, positive key `p` and distractor keys `d[i]`, give
the correct description a high probability under
`softmax([q·p, q·d[1], …] / temperature)`. Swap query and positive
and repeat. Use the same relation for both directions only when the
two descriptions are equivalent.

**First measure event content.** Freeze the existing writer. Give a
small readout the correct cached message, with no text, child access
or source ID. Score giver, object and recipient jointly on both
directions of each transfer. Hold out wording, actor pairs and event
locations. Verify the readout with known correct role vectors and
shuffled messages. Report what the supervised readout can recover.

**Separate similarity test.** Fit only the search projection on the
same cached messages. Use independent dropout in both arms.
In one arm the two inputs describe the event with identical words.
In the other they use different descriptions. For example, generate
both from a single record of giver, object and recipient. Hide those
fields from the model. Reserve separate templates and pairs of people
for evaluation. This lets us test a specific distinction with reliable
labels. It cannot establish spontaneous discovery of event meaning.
If a frozen projection fails, the writer may need to change too.

## What would change our minds?

* **Start small.** Verify reciprocal paraphrases and reversals with a
  deterministic text scorer. Balance actor order and answer position.
  Hold out whole events, name pairs and wording families. Split before
  augmentation and deduplicate across splits. Use [PAWS](https://arxiv.org/abs/1904.01130)
  as an independent high-overlap language check. If a word-count or
  name-position shortcut solves the task, repair the examples first.
* **Measure by depth.** Require the correct description to outrank the
  reversal for both actor orders. Track held-out passage retrieval,
  full event recovery and the first level losing a correct path.
  Test one depth beyond training with a shared or deterministic depth
  encoding. The current tree has a finite learned level table.
* **Detect collapse or drift.** Check unrelated-pair cosine, effective
  rank, slot redundancy and how often a few nodes win. Compare raw and
  merged score distributions. [F620](llm-fundamentals/00620-e5-geometry/README.md)
  found severe score drift even while vectors stayed distinct.
* **Scope each stop to the failed test.** If changing the event leaves
  role answers unchanged, investigate the writer and readout before
  claiming event fidelity. If search loses to averaging, pause scaling
  that standalone search method and [keep summaries that pass their
  own test](#when-to-keep-a-summary). [F364](llm-fundamentals/00364-subword-reencode/README.md)
  illustrates how the same recovered text can yield different search keys.

The new hypothesis is that **different descriptions of the same event
at several depths** will teach a more useful similarity than nearby
text alone. [F327](llm-fundamentals/00327-subword-sibling/README.md)
predicted hidden siblings above chance while related-word retrieval
stayed at chance. [F332](llm-fundamentals/00332-subword-align/README.md)
improved the forecast and hurt both search tests when the two losses
shared a key. [F625](llm-fundamentals/00625-e5-latent/README.md) found
some article gains from gap prediction that did not carry to conversation
retrieval. A better forecast alone would leave the hypothesis unresolved.
