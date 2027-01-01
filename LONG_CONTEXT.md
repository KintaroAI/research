# Long context and searchable memory

Use [the associative memory suite](MEMORY_EVAL.md) for open tests of retrieval,
indirect cues, revisions and linked evidence. See [F611](llm-fundamentals/00611-associative-memory/README.md)
for the distinction between finding one source and recovering a full chain.

**29 December 2026** · [Research handoff](REUSABLE_PREDICTORS.md#where-to-resume) · [Our text experiments](TOOLBOX.md#causal-block-summaries-and-crossed-channels)

[Recursive attention, search and memory over time](RECSA_STUDY.md) · [Inspect 104 experiments](/home/user/data/research/2026-12-30-recsa/index.html) · [Offline notebook](/home/user/data/research/2026-12-30-recsa/notebook.zip)

[30 December · Tree memory study](TREE_MEMORY_STUDY.md) ·
[Storage comparison](/home/user/data/research/2026-12-30-tree/storage.html)
· [Reading across updates](/home/user/data/research/2026-12-30-tree/versions.html#second)

[Test a new attention algorithm offline](ATTENTION_REPLAY.md) using real saved queries.

**The important distinction is between accepting a long prompt and using its details.**
At a million tokens, a full causal layer has 500,000,500,000 allowed
query–key pairs per head. A system can reduce memory traffic, change
which pairs it evaluates, compress history or look information up.
Each choice needs a different test. For example, the published
[GPT-5.4 MRCR v2 eight-needle results](https://openai.com/index/introducing-gpt-5-4/)
fall from 97.3% at 4–8K to 36.6% at 512K–1M. That is one retrieval
test. It does not reveal the underlying implementation.

## How to evaluate a candidate without training

Start with a capable frozen reader. Keep the weights, tokenizer,
text, positions and number of available reads fixed when comparing
routing rules. A direct substitution tests compatibility. Its
results cannot tell us how much a different training recipe might
help.

| Question | Established test | Adaptation for our small reader |
|---|---|---|
| Can it retrieve one fact wherever we put it? | [Lost in the Middle](https://arxiv.org/abs/2307.03172) and [RULER](https://arxiv.org/abs/2404.06654) | Sweep position separately from length. Replace just the fact and require both versions correct. |
| Can the reader distinguish similar events? | [MRCR](https://huggingface.co/datasets/openai/mrcr/blob/main/README.md) | Repeat an event, vary which occurrence the continuation needs, and keep earlier occurrences as distractors. |
| Does it rely on matching words? | [NoLiMa](https://arxiv.org/abs/2502.05167) | Remove shared names or exact phrases. First check that the model knows the association at short range. |
| Can it combine facts? | [BABILong](https://arxiv.org/abs/2406.10149) and [RULER](https://arxiv.org/abs/2404.06654) | Give one character an object and later move that character. Check whether both facts affect the predicted location. |
| Does prediction improve? | [LongPPL](https://arxiv.org/abs/2410.23771) | Compare identical targets after a short reset and with full history. Show both overall loss and performance on targets that require the old clue. |
| Does this matter for real tasks? | [LongBench v2](https://arxiv.org/abs/2412.15204) | Reserve instruction and multi-document tests for a reader with demonstrated short-form task competence. |

These examples adapt the tasks to TinyStories. A tiny next-token
model may fail to follow benchmark instructions even when it
has found the right evidence. Qualify the task with an easy
version and a supplied address. Check the strongest local-only
method has **no path** to the altered earlier evidence when
testing reach. A long input can contain zero suitable questions.

### Two different candidates

1. **An attention rule.** Save rotated queries, keys, values
   and reference outputs once. Run [offline replay](ATTENTION_REPLAY.md).
   Measure output error after combining values, distribution
   error, actual reads and index traffic. Replay keeps the original
   query fixed. Run each promising replacement in every layer
   of the frozen reader and measure the resulting changes in
   predictions. A hierarchy with its own position rules needs
   access to the corresponding unrotated tensors.
2. **A retrieved passage.** Run the same reader with the passage,
   recent history alone, an unrelated passage and a supplied
   correct passage. The difference in log probability of identical
   targets measures how much that passage helped. [REPLUG](https://arxiv.org/abs/2301.12652)
   also uses a frozen language model to evaluate retrieval.
   For a live decision use only earlier observations and their
   realized outcomes. Score on unseen text. Keep a separate
   missing-source test, recording both the number and size of
   losses. A reader can favor a candidate on the same text that
   selected it and gain little on the continuation.

Report speed, storage and quality separately. State what happens
on the first request, after preparation, and at each query budget.
A useful context limit needs a predefined quality floor, passing
short controls and results across several positions. A successful
kernel launch at a given length establishes capacity only.

## What the cost depends on

Use T for sequence length, D for model width, B for a block size,
W for the local window and K for a fixed number of selected blocks.
Hold width, head count and depth fixed when varying T.

* **Within each token** the Q, K and V projections, output map and
  feedforward layers usually cost O(T D²) together for fixed expansion.
  The [Butterfly and Cycle comparison](llm-fundamentals/00173-channel-clock/README.md)
  changed this part. Both still allowed every causal token pair.
* **Across tokens** full attention compares each query with all earlier
  keys and combines the corresponding values. Training or processing a
  fresh prompt takes O(T² D) attention arithmetic. Generating one new
  token with a populated KV cache takes O(T D) attention arithmetic.
  Retained keys and values grow linearly in T.
* **Finding what to read** costs work too. At fixed B, ranking all T/B
  blocks for every query still takes quadratic work over a prompt.
  Count index construction, updates, search, exact reads and any dense
  teacher separately. Peak memory, wall time and useful recall need
  measurements even when the arithmetic is favorable.

## Methods by bottleneck

These are published designs. The local evidence below uses small
byte models. A byte here is a different unit from a production tokenizer's token.

| Need | Mechanism and example | What remains expensive or uncertain |
|---|---|---|
| Execute full attention efficiently | [FlashAttention](https://arxiv.org/abs/2205.14135) tiles exact attention without storing the whole score matrix. [Ring Attention](https://arxiv.org/abs/2310.01889) circulates blocks across devices. [Large World Model](https://arxiv.org/abs/2402.08268) progressively trains up to a million positions. | Full pair work, hardware and communication. Useful dense control. |
| Extend positions | [YaRN](https://arxiv.org/abs/2309.00071) rescales rotary frequencies. [Qwen2.5-1M](https://arxiv.org/html/2501.15383v1) trains up to 256K and uses Dual Chunk Attention to extend positional reach, along with sparse inference and chunked prompt processing. | Position handling by itself leaves pair counts unchanged. Check transfer to longer distances. |
| Store fewer KV bytes | [GQA](https://arxiv.org/abs/2305.13245) shares KV heads, [MLA](https://arxiv.org/abs/2405.04434) caches low-rank representations and [KIVI](https://arxiv.org/abs/2402.02750) quantizes the cache. | Less storage or bandwidth per position. An exhaustive lookup still grows with T. |
| Give nearby text priority | [Longformer](https://arxiv.org/abs/2004.05150) mixes sliding windows with selected global positions. | O(TW) with bounded global positions. A causal implementation must prevent global tokens from carrying future information. |
| Retain a compressed past | [Infini-attention](https://arxiv.org/abs/2404.07143) combines local attention and a recurrent associative memory. [MiniMax-01](https://arxiv.org/html/2501.08313v1) mixes seven linear layers with one softmax layer. | Fixed-state recurrence can scale linearly. Intermittent full layers keep a quadratic term. Test collisions between similar cues. |
| Compress and reopen selected detail | [Native Sparse Attention](https://arxiv.org/abs/2502.11089) combines compressed, selected and local information. [DeepSeek-V4](https://arxiv.org/html/2606.19348v1) combines a local 128-token window with selection over 4× compressed entries or broad access at 128× compression. | Fixed compression greatly reduces constants. Scanning all compressed keys still scales quadratically over a prompt. |
| Group by similarity | [Reformer](https://arxiv.org/abs/2001.04451) hashes and sorts tokens, then attends in neighboring buckets. | O(T log T) under fixed bucket and round budgets. Similar keys can fall across boundaries. Check causal masking and sorting overhead. |
| Find matching history outside the normal attention path | [kNN-LM](https://arxiv.org/abs/1911.00172) mixes retrieved continuation probabilities with an LM. [Memorizing Transformers](https://arxiv.org/abs/2203.08913) retrieve prior internal keys and values. | Index construction, approximate search and access policy. For literal repeat queries compare a direct suffix table, including storage. |
| Search from coarse to fine | [HiP](https://arxiv.org/html/2406.09827v2) recursively prunes candidates. [PISA](https://arxiv.org/pdf/2609.31093) searches pooled key blocks and reads original KV entries. | Fixed fanout and beam allow O(T log T) routing. Early mistakes can make good leaves unreachable. |

## What would make our hierarchy searchable?

A query such as “what came after this phrase?” can select a different
path on the **same history**. Here each leaf is a block of exact past tokens.

```text
                 completed history               recent tokens
                  /              \                always exact
           older half          newer half
            /      \             /     \
          A          B          C       D
                    / \
             exact B1  exact B2
```

1. Keep recent tokens exact. Form parent summaries by merging completed
   children. A partial block can only expose its causal prefix.
2. Rank the available children for this query. At each depth expand at
   most K winners. Neither a future query from the same block nor a
   future key may enter the decision.
3. Read the selected leaves in detail. A separate option retains
   rejected siblings as disjoint summaries. Adding log(number of keys)
   to a mean-key logit preserves multiplicity exactly for identical keys.
   For varied keys it is approximate. See [CompKV](https://arxiv.org/abs/2609.26300).
4. Compare to [HISA](https://arxiv.org/html/2603.28458v1)-style flat
   block selection. Compare mean summaries to coordinate bounds such as
   [Quest](https://proceedings.mlr.press/v235/tang24l.html) or learned
   multi-key summaries such as [ZHA](https://arxiv.org/html/2610.42112v1).
   A probability threshold alone does not cap the number of visits.

With a cached binary index and constant K, a query visits at most
O(K log(T/B)) nodes and reads O(W + KB) exact entries. Fixed-size
summaries can be built bottom-up in linear total work. Retaining exact
leaves still takes linear memory. Searching more branches as T grows
changes the bound. An exhaustive teacher may make training quadratic
even if the deployed search is bounded. Measure actual crossover against
fused attention. PISA's Table 4 compares selectors, a narrower claim
than an end-to-end model speedup.

## Learned summaries

The [append-only tree proposal](LEARNED_SUMMARIES.md#an-append-only-tree-with-a-learning-reader)
keeps each completed summary and its children while the reader learns.
It combines chronological grouping with [query-dependent retrieval](LEARNED_SUMMARIES.md#how-much-of-this-is-rag).

[Can a memory become a language?](LEARNED_SUMMARIES.md) describes
an encoder and decoder for a sequence of visual or text latents.
Test memory, communication and reuse of symbols separately.

[One Transformer per tree level](LEARNED_SUMMARIES.md#a-separate-transformer-at-each-time-scale)
is a future test of prediction at several time scales. Give each
upper model only its own completed summaries and measure forecasts
of the next event independently of exact leaf reconstruction.

## Still scenes and rare changes

[Design note on expanding a search and merging repeated leaves](ATTENTION_BUDGETS.md)

**Research idea from the user, 29 December 2026.** Imagine staring
at a white ceiling for a minute. The patch tokens may be nearly
constant. A single moving spot could be the most important part
of the minute. Can an online tree retain the spot, its location
and the time it appeared while collapsing the background?

* **Merge quiet regions.** For each head and spatial track maintain
  count, start and end times, mean key, mean value and a bound on
  the largest deviation from the mean. Test both pairwise sibling
  merges and shared representatives for similar leaves in different
  branches. When sharing storage keep occurrence times and multiplicity
  separate. Only count occurrences visible to the current query.
* **Keep exceptions.** Split an outlier into its own leaf. The average
  alone can hide a flash or a slow drift. Detect change before
  overwriting details and start a new interval at a boundary.
  Initially retain the original leaves outside the active index.
  Compare reversible compression with irreversible pruning. Increasing
  a later read budget cannot restore discarded evidence.
* **Preserve the vote.** For a query seeing all `n` entries with the
  same effective key and bias, one representative with that key,
  the mean value and an extra `log(n)` on its score gives the exact
  softmax output. The total unnormalized weight is multiplied by
  `n` and its weighted value is the original sum. The unit of equality
  is the **projected key after position handling**. Matching pixels
  alone do not guarantee matching keys, masks or relative biases.
  For near matches, a radius `r` on key deviations bounds individual
  scaled score changes by `norm(q) * r / sqrt(d)`. This does not
  guarantee preservation of the final prediction. Test value drift too.

**First test.** Use a stationary patch stream with sensor noise,
gradual light change, one-frame events and repeated events at different
locations. Ask whether an event occurred, where, how often and in what
order. Include a blank control. Compare full memory, periodic sampling,
counted means, merging with exceptions, and deleting duplicates without
counts. Match storage budgets, then compare event recall, false alarms,
timing error, future-frame loss, retained bytes including metadata, update
cost and lookup time. Check that vision itself preserves every event
before testing memory. Vary still duration and insert a distractor that
resembles the event. This remains a proposal for video.

## Evidence from this repository

| Observation | Implication for a test |
|---|---|
| [F161](llm-fundamentals/00161-tree-long/README.md) pooled progressively older ranges. Erasing those summaries cost only 0.00034 and 0.00063 bits/byte at 8,192 bytes. | Short stories packed together can reward local prediction. Test distant access directly. |
| [F162](llm-fundamentals/00162-name-landmarks/README.md) preserved 106 and 112 of 128 changed-name pairs with a capitalization heuristic. Ordinary loss increased by 0.41 and 1.22 bits/byte. | Require ordinary loss beside recall. |
| [F163](llm-fundamentals/00163-prefix-keys/README.md) exposed prefix overlap. [F164](llm-fundamentals/00164-sparse-layers/README.md) needed three full layers for both tests in a frozen reader. | Balance positions, compare a fixed first block and disclose any dense fallback. |
| [F52](llm-fundamentals/00052-share-predictions/README.md) combined suffix counts and a neural predictor. | Use a cheap literal-match control before crediting learnable similarity. |

### Search experiments

* [F174](llm-fundamentals/00174-search-routes/README.md) traced the
  four-leaf beam in frozen full attention. It found 75–77% of peak
  remote blocks. Even optimal exact reads captured only 17–19% of
  remote probability. [Explore a query](/home/user/data/research/llm-fundamentals/exp_00174/001_routes/comparison.html).
* [F175](llm-fundamentals/00175-search-reader/README.md) ran the
  sparse policies in every layer. Query search with summaries beat
  recency at equal reads on both starts. It still cost about 0.061
  extra bits/byte and took longer than Full at 8K.
* [F176](llm-fundamentals/00176-search-layers/README.md) restored
  one full layer at a time. Layer two recovered over half the loss
  gap. Grouping layer one by byte damaged predictions.
* [F177](llm-fundamentals/00177-search-groups/README.md) split
  skipped regions in layer two into eight groups. Keeping nearby
  bytes together improved both starts. Key clusters had no clear lead.
* [F178](llm-fundamentals/00178-attention-replay/README.md) exported
  complete attention matrices and a [portable replay tool](ATTENTION_REPLAY.md).
  The previous query found similar blocks but more than doubled output error.
* [F179](llm-fundamentals/00179-attention-sharing/README.md) kept
  current query weights while sharing the search for 32 bytes.
  That passed the offline output test. Sharing 128 failed.
* [F180](llm-fundamentals/00180-search-tiled/README.md) confirmed
  that eight groups per skipped node improved both starts with
  32-byte sharing. Search beat recency on one start. Full ran faster.
* [F181](llm-fundamentals/00181-search-speed/README.md) captured
  BF16 prompts. Tree32 saved 4.24% at 32K and cost 0.067 more
  bits/byte at 8K. No method qualified on both.
* [F182](llm-fundamentals/00182-attention-budget/README.md) built
  [progressive search](ATTENTION_REPLAY.md#increase-a-querys-budget).
  All leaves reproduced dense. At 16 leaves the gain over shuffled
  addresses was below target. [Try different budgets](/home/user/data/research/llm-fundamentals/exp_00182/001_budget/comparison.html).
* [F183](llm-fundamentals/00183-attention-allocate/README.md)
  allocated a fixed total across four heads. Early signals gave
  only small gains. [Open design questions](ATTENTION_BUDGETS.md).
* [F184](llm-fundamentals/00184-search-bind/README.md) found that
  even Full can select a digit present in the text almost always
  without binding it to its letter. Require both counterfactuals.
* [F185](llm-fundamentals/00185-search-shift/README.md) gave
  each input half the preceding embedding. Both adapted readers
  solved every test question. A delay of two also worked once.
* [F186](llm-fundamentals/00186-search-lookup/README.md) found
  that rerouting at the question improved recall. Exact attention
  on that row recovered all groups on one start and 71/96 on the other.
* [F187](llm-fundamentals/00187-search-suffix/README.md)
  recomputed a causal suffix. Restoring 32 positions met both
  recall gates, 1024 gave perfect outcomes. Confidence missed errors.
* [F188](llm-fundamentals/00188-search-exception/README.md) kept
  the most unusual key in each group separate from the rest.
  Both frozen synthetic readers passed without any dense fallback.
* [F189](llm-fundamentals/00189-search-transfer/README.md) found
  lower loss than equal-slot controls on 32/32 ordinary passages
  for both starts. Full was more accurate and faster.
* [F190](llm-fundamentals/00190-latent-message/README.md)
  compressed eight text states to one. The original reader kept
  86.72% of top choices at completed group boundaries.
* [F191–F194](LEARNED_SUMMARIES.md#first-evidence-on-text)
  tested a new reader, actual storage precision and failures on
  paired words. [Study guide](/home/user/data/research/2026-12-29-search/index.html)

## Evaluation checklist

* Establish that a correct leaf and its contents can change the answer.
  Shuffle the association while conserving the available values.
* Hold memory fixed and vary queries. Spread answers across all regions,
  including the middle. Compare equal-budget random, first and recent
  choices and a full search. Inspect misses at each level.
* Separate leaf recall, prediction with a known good leaf and deployed
  prediction. Check unrelated text, absent cues, new spellings and
  longer lengths. Label any task-specific tags and synthetic prompts.
* Time construction, prompt processing and cached steps separately.
  Count bytes stored, candidates scored, discarded nodes and exact reads.
  Perturb future inputs and compare the actual prefixes.

### Where to widen the view

[F210](llm-fundamentals/00210-span-probe/README.md) narrowed
the frozen Dense models to the current causal and one previous
128-byte block. Widening just the last layer to four previous blocks
recovered 92 and 90 medium distance names, versus Dense 95 and 98.
Any other individual layer recovered at most two. Ordinary bits per
byte more than tripled and none of the 640+ pairs survived. Test
ordinary prediction and evidence at gaps beyond the window separately.

### Can we train with this exact layer?

[F213](llm-fundamentals/00213-branch-bridge/README.md) trained
with hierarchical K/V in the first three layers and an exact window
in the fourth. Extending it from one to four preceding blocks
lowered validation bits per byte from 1.2811 to 1.1681 at 6k steps.
Training still ran at 1.69× Dense. The limited-window baseline at
all four layers reached 1.1744, so remote use still needs a test.

### Preserve both content and counts

[F215](llm-fundamentals/00215-remote-votes/README.md) restored
92.92% and 89.42% of the extra loss in the frozen Wide4 reader
with eight old K/V averages weighted by their group sizes. This
missed the 90% threshold on one start. Giving each average only
one vote restored under 4%. Weighted zeros made both starts worse.
Medium recall reached 95 and 99 pairs, far recall just one each.

### Spend more resolution near the present

[F220](llm-fundamentals/00220-fold-votes/README.md) used 32
count-weighted groups per doubling band outside a local window.
At equal slots this saved 0.01031 and 0.00878 bits per byte over
uniform resolution. Reading an 8K prompt was 2.24× as fast as
Dense. Even 64 groups per band missed the 0.05-bit margin on one
start. Long-gap recall and memory use remain concerns.

### Move the story and its position codes separately

[F221](llm-fundamentals/00221-name-place/README.md) held
the gap between mentions fixed. Dense recovered 41 and 42 far
pairs near the start. Using later position vectors alone reduced
that to 6 and 8. Adding 6,144 real bytes with those same vectors
available to the story gave 107 and 105. Native Key recovered
only 7 and 2 far pairs with the prefix. Always give the actual
query location as well as the gap. The position-only intervention
is an unusual input. The residual effect includes both contents
and access to the preceding history.

### A faster trained tree can still miss a name

[F202](llm-fundamentals/00202-branch-long/README.md) trained
matched 3.22M-parameter models at 8,192 bytes for 100,000
updates each. Key kept one unusual key and the mean of the rest
at each distance range. Training throughput was 1.68× and 1.71×
Dense on the same respective cards, with lower ordinary loss.
Picking the unusual key helped versus a random choice, 13 and
14 medium pairs against four each. Dense got 97 and 95. These
are story pairs at 256–511 bytes of separation near the start.

### Spend more of the same budget just beyond the window

[F223](llm-fundamentals/00223-fold-front/README.md) shifted
a fixed number of votes toward the nearest excluded blocks.
Against equal counts per band this lowered loss by 0.01919
and 0.01959 bits/byte. Front64 read 8K prompts at 1.72× Dense
throughput. At gaps of 640+ bytes, it kept only 10 and 17 pairs
against Dense 33 and 41. Doubling votes per band to 128 gave
30 and 38 at 1.253× and 1.255×. Those speed margins are small
and the memory peaks much higher than Dense. The weights were
trained with full attention. Neither training speed nor cached
generation was measured here.

### Train the final layer with a larger local window

[F214](llm-fundamentals/00214-bridge-long/README.md) trained
Bridge using three Key layers and one layer that sees four
previous 128-byte blocks plus the current prefix. On the same
4090 and start, training throughput was 1.70× Dense. Medium
pairs reached 112 against Dense 97 and Narrow 4. The second
Bridge got 107 versus Narrow 2. Reducing the window on those
trained weights gave one pair each. Removing the lower remote summaries left
110 and 105. The primary test passed on the first start. The
separate test of the summaries fell short. Both Bridge readers
scored zero at gaps of 640 bytes and above on the original
stories. Keep a test beyond the maximum direct window.

## Does an age-band reader retain remote names?

Follow the [Fold and tree study](FOLD_STUDY.md) for the placement,
adaptation and incremental cache comparisons. Moving the same stories
6,144 bytes later retained the medium-distance result. At long distances
[F227](llm-fundamentals/00227-fold-placement/README.md) kept 83 and
78 correct pairs against 106 and 103 for Dense. The short prompt gave
a more optimistic picture.

## When should a query reopen a summary?

Start with the [8K comparison](FOLD_STUDY.md#what-changed-when-we-opened-the-tree).
On open TinyStories passages, the trained Recent tree already had low
next-byte loss. Restoring four paths per head in the final layer rescued
121 and 132 hidden name pairs while making little difference to ordinary
loss. [F248](llm-fundamentals/00248-path-deploy/README.md) achieved
1.26× Flash Dense prompt throughput on a 3090 with more graph memory.
[F247](llm-fundamentals/00247-path-stream/README.md) reached 1.15×
when fed one byte at a time with different weights and precision.

The live cover grows logarithmically with context. Keeping access to
every old leaf requires a linear archive. [F255](llm-fundamentals/00255-path-values/README.md)
lost most of the recall gain when it discarded the archived values.
[F256](llm-fundamentals/00256-path-detail/README.md) recovered all the
paired decisions using quantized sibling differences and full keys.
Verify the actual cache before relying on its projected footprint.

Longer prompts demand a separate check. With the same spelling gap,
moving to 16K broke the full reader. [Training at 16K](llm-fundamentals/00254-path-learn/README.md)
partly repaired ordinary loss and left Dense below the recall threshold.
Keep the longer [speed results](llm-fundamentals/00244-path-precision/README.md)
separate from evidence of usable memory.

## Which memory should the reader consult?

The [four-hour retrieval comparison](RETRIEVAL_STUDY.md) separated
two tasks. At known resumption times, a similarity tree and postings
for words and pairs found complementary sources. At 98,304 records
per bank, [F583](llm-fundamentals/00583-recsa-paircost/README.md)
paid 8.84 times the cost of predicting from recent words. For a
continuous 16K history, keep a strong recent forecast and use local
surprise to decide whether to open a passage.
[F585](llm-fundamentals/00585-recsa-changeclock/README.md) saved
10.01% of prepared-index time on intact text. A strict budget in
[F587](llm-fundamentals/00587-recsa-bucket/README.md) could save up
eight reads for bursts. That held up when returns were rare.

Measure **the same target with and without the distant source** and
also report absolute cost. [F589](llm-fundamentals/00589-recsa-topicjoin/README.md)
found a larger retrieval gain on a much harder version of the same
continuations. Compare missing segments within a recognizable story
and returns after another story. Keep uninterrupted text in the test.
The evidence does not yet establish a useful second hop, one combined
deployment or an asymptotic speedup.
