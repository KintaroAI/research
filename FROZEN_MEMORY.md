# Can a frozen language model use two compressed memories?

**31 December 2026.** [Resume](REUSABLE_PREDICTORS.md#where-to-resume) · [Earlier retrieval study](RETRIEVAL_STUDY.md)

[Open all eight demonstrations](/home/user/data/research/2026-12-31-frozen/study.html) · [Offline copy with reports and code](/home/user/data/research/2026-12-31-frozen/frozen-memory.zip)

## What we learned in thirteen comparisons

**Saving a relation before the next question can help.** The best
evidence came from changing who acted on whom. In [F602](llm-fundamentals/00602-memory-transfer-roles/README.md)
we asked a frozen model who owned a box before and after a transfer.
Later we revealed what the box contained. Saving the two names
completed 120/128 panels in each vocabulary. With the same number
of calls, asking about the object after providing the whole English
story completed 104 and 87. Telling the writer which roles matter is
a considerable advantage. A parser that knows both templates got
everything right.

| Question | Evidence | Remaining uncertainty |
|---|---|---|
| Can we get useful memory without tuning the reader? | [F595](llm-fundamentals/00595-memory-reuse/README.md) and F602 saved conclusions with frozen Qwen2.5-3B-Instruct. | The program decides when to ask, what to extract and how to read it. |
| Can archive work grow as N log N? | [F597](llm-fundamentals/00597-memory-index/README.md) used a balanced index of fixed keys and timestamps. At 131,072 writes a lookup visited at most 20 nodes. | One read or write costs O(log N), storage O(N). This assumes bounded keys, a bounded number of lookups per event and short prompts. Dense attention is unchanged. |
| Can a first answer select another memory? | [F599](llm-fundamentals/00599-memory-repair/README.md) used the real predicted name to read an updated schedule. It solved 77/128 familiar panels. Stale and recent controls solved zero. | Names are exact identifiers. A bad first guess can select a valid but unrelated record. |
| Can a small helper combine two continuous summaries? | [F600](llm-fundamentals/00600-memory-width/README.md) did so in 17,408/17,408 forced-choice cases using an unfitted greedy rule. [F601](llm-fundamentals/00601-memory-insufficient/README.md) also counted how many plausible links existed before answering. | A trained word selector, fixed clause boundaries, a known sequence of steps and a 32-name readout supply most of the structure. |
| Did a private semantic language emerge? | [F591](llm-fundamentals/00591-memory-bridge/README.md) reconstructed 492/492 records yet a joint reader solved no complete scenes. Word-aligned slots proved much easier to use. | Reconstruction and high accuracy on shared words are insufficient. We have no evidence for autonomous discovery of roles or free-form reasoning in opaque summary tokens. |

### A useful failure to remember

The binary helper learned to avoid the requested object, then avoid
the other object's owner. That recovered all the familiar binary
answers with zero correct first choices. Testing more boxes exposed
the failure. Fitting from a small positive initialization fixed the
wider task, but the correct matches were already ranked first before
training. Following the strongest link at each step sufficed.
[Inspect the actual probabilities](/home/user/data/research/2026-12-31-frozen/width.html).

On six-box queries the replacement-word errors of the original
confidence rule were all on “map”. A simple sentence mean did
better. Swapping the actors in one sentence then defeated the mean.
**The appropriate test for meaning is to preserve the words and
change the relation.** This applies both to the initial record and
to each decision made from it.

### Follow-up

[Continuous memory](CONTINUOUS_MEMORY.md) implements the first test in [F603](llm-fundamentals/00603-memory-transfer-history/README.md). The original proposal follows.

Try one uninterrupted stream of transfers with a single active
context. Write the directed roles from F602 once per event. Index
the immutable versions as in F597. Follow a predicted name as in
F599. Require a missing or ambiguous link to produce a request for
better evidence. Include multiple transfers involving the same
people and held-out verbs. Score the first wrong step, the eventual
answer, refusals on valid evidence and how many tokens and lookups
were spent. Compare with the whole English history at equal calls,
a template parser and supplied-address controls. These parts have
been tested separately. See the follow-up for the measured scope.

## What did we actually compress?

* Two observations are recorded independently. Subsequent questions
  use the same records. Only one Qwen2.5-3B-Instruct context is active
  per example. Qwen weights never change. Training adjusts a small
  writer or adapter, where indicated.
* The first test changes the object in each colored box and then
  changes who has each box. Ask about both objects. A scene requires
  all eight correct answers. An unseen pair uses familiar words in
  a combination excluded from training.
* The later test saves two owner predictions. An observation then
  places the owners in different cities. A group now needs 16 correct
  answers. Each of 128 scenes has four order combinations. Supplying
  the right owner vectors still leaves reader errors.
* The tree writer in F591–F593 produces two 256-dimensional vectors
  per record. The F594 word selector uses four 2,048-dimensional
  vectors. F595 stores two object vectors and two predicted owner
  vectors. These consume more storage than a few token IDs. The
  prompt scaffold, fixed number of roles and correct addresses
  in F590–F595 are significant prior knowledge. This stage cannot
  establish general language understanding or search efficiency.

## Findings

### [F590](llm-fundamentals/00590-memory-reader/README.md) · Qualify the two-record reader

Inverse English solved 88/128 complete scenes. Direct English solved 65/128 and missed the row floor. Compact text solved 87/128. Both records are supplied and names are scored as a pair. Reverse either assignment, ask about both objects and split by clause order. Direct English got only 1/62 complete scenes in opposite order.

### [F591](llm-fundamentals/00591-memory-bridge/README.md) · Fit an independent adapter on answer supervision

Both adapters solved 0/128 complete scenes after 1,024 updates. One frozen reader, two objectives and one seed leave better interfaces open. Audit each record through a one-hop question. The original decoder recovered all 492 records, yet the joint adapter scored only 504/1,024 against 961 for English.

### [F592](llm-fundamentals/00592-memory-ground/README.md) · Ground four lexical positions independently

A frozen reader solved 76/128 complete scenes from continuous vectors with punctuation. Removing punctuation left 8/128. Compact text solved 87/128. The translation targets specify roles and words. The 37 positions equal compact text in length. Separate usable content from similarity. Both original and mapped vectors failed every reordered cosine comparison.

### [F593](llm-fundamentals/00593-memory-transfer/README.md) · Reuse the exact message across questions

The same vectors solved 26/128 scenes in reverse versus 94 with English. Changing both verbs left 0/128 forward scenes versus 84 with English. Neither alignment nor the product key transferred across all wording changes. Check both directions, then separately rephrase each source. Comparing both alignments solved all 246 pure reordering pairs after lexical mapping.

### [F594](llm-fundamentals/00594-memory-objective/README.md) · Compare three signals for choosing words

Teaching the word roles solved 88/128 scenes with changed verbs. Answer labels and teacher probabilities each solved zero. The positive control supplies the desired words and uses a fixed reader scaffold. Only one fit per objective. Keep substitution, order and reverse questions separate. Supervised lexical slots passed every paired lookup but only 24/128 reverse scenes.

### [F595](llm-fundamentals/00595-memory-reuse/README.md) · Reuse a saved conclusion after new evidence

A saved conclusion solved 249/512 location groups versus 83 with one read of the original facts. Direct color matching solved 364. Two intermediate calls, explicit roles and supplied records. No clear advantage over discrete storage. Match reasoning calls. Two owner queries on original English solved 273 groups. The gain over compressed inputs was uncertain.

### [F596](llm-fundamentals/00596-memory-covariance/README.md) · Discover a shared key from neighboring records

Paired events recovered every familiar role in three starts. Shuffled events also passed every local lookup. One start reversed both roles. Two changing words per sentence and pretrained embeddings are strong priors. The product key cannot distinguish a common role reversal. A counting rule also solved 87/128 original scenes. The mean pairing gain missed 10 points in both primary tests.

### [F597](llm-fundamentals/00597-memory-index/README.md) · Index an association and keep the old versions

At 131,072 writes a lookup visited at most 20 nodes. Discrete roles found 65,536/65,536 familiar versions and 64,032 with unseen words. Fixed-width grammar, at most 5,880 written meanings per vocabulary. Logarithmic lookup only. No dense attention speed claim. A rule using the two changing words in each clause found every requested version. The consistent 96-bit projections found 86.84% and 51.51%.

### [F598](llm-fundamentals/00598-memory-recall/README.md) · Return to an activity after other writes

The learned key found 1,024/1,024 familiar records and 924 with new words. Four stored word IDs supported 77 and 61 complete scenes out of 128. Four IDs stored only the payload. Current cues were continuous and fixed templates supplied structure. Charge missed retrievals even if the answer is right. Literal clause keys found all records in both streams.

### [F599](llm-fundamentals/00599-memory-repair/README.md) · Let a predicted name choose the next read

A predicted owner recovered 77/128 complete scenes with updated schedules. The distilled helper and an exact join each solved 128. With replacement words they each solved 108. Two inverted decisions can cancel. The grammar, timing and query sequence are fixed. Changing the address after reading the first record beat the most recent relevant record, even with all misses charged. Check each internal choice.

### [F600](llm-fundamentals/00600-memory-width/README.md) · Test the two-choice shortcut on larger sets

The original fit got every binary answer right and every first box wrong on familiar words. With four boxes it got 1,185/2,048. A positive start gave 2,040. Two supplied records, a unique answer and a fixed 32-name readout. No benefit over the strongest unfitted route. Trace both choices. Greedy vector matching without fitting the six coefficients gave 17,408/17,408 in a follow-up. F596 had already learned the slots.

### [F601](llm-fundamentals/00601-memory-insufficient/README.md) · Know when a summary lacks evidence

Greedy vectors solved 254/256 familiar and 247/256 replacement panels with missing and conflicting evidence. Ordinary sentence means solved 254 and 256. Thresholds used labeled pilot cases. Each clause had only one possible person and the records were supplied. Count competing links locally. Always include a plain mean when the correct relation can be found by word overlap.

### [F602](llm-fundamentals/00602-memory-transfer-roles/README.md) · Preserve who gave what to whom

Saving the previous and current owners solved 120/128 panels per vocabulary. Asking Qwen later with all facts solved 104 and 87. Sentence means solved zero. Roles, wording and the event address were supplied. Each vocabulary used 24 recurring name pairs. Use paired role reversals with identical word bags. A frozen writer can record ordered roles for later questions. A template rule solved all 128.
