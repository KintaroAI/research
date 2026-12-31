# Can a frozen language model use two compressed memories?

**31 December 2026.** [Resume](REUSABLE_PREDICTORS.md#where-to-resume) · [Earlier retrieval study](RETRIEVAL_STUDY.md)

[Inspect 25 conditions and change a fact](/home/user/data/research/2026-12-31-frozen/index.html)
· [Follow a conclusion into a later event](/home/user/data/research/2026-12-31-frozen/cities.html)

**A frozen reader can use a saved conclusion on these open tasks.**
The largest gain came from deciding who had each object before the
next observation arrived. Compression by itself has no established
accuracy advantage. One explicit rule for matching colors remains
stronger than asking the model to do the same operation.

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
