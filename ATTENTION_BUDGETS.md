# Attention that can spend more time looking

**Design note · 29 December 2026** · [Research plan](REUSABLE_PREDICTORS.md#where-to-resume) · [Long-context approaches](LONG_CONTEXT.md) · [Run an offline test](ATTENTION_REPLAY.md)

The user's proposal is to give a predictor two choices. **How
closely should I inspect the past for this question? How much of
the past needs to remain distinct?** A hard question may deserve a
longer search. A minute spent looking at a white ceiling may need
very little storage. A fly crossing the ceiling could be the only
detail the next question asks about.

Keep those choices independent. A cheap read today can leave a
complete record for tomorrow. Deleting the record changes what a
future question can ever recover.

## 1. Expand one query until the answer is good enough

1. Protect the local causal window. Cover the entire older prefix
   with non-overlapping tree nodes. A node stores a mean key, a mean
   value and the number of entries it represents.
2. Have the new query select promising branches. Replace a parent
   by its children when opened. Retain the siblings and every
   previously opened leaf. Never count a parent and its children
   together.
3. At any stopping point, each region still contributes to the
   softmax. A group of size `n` has score
   `dot(q, mean_key) / sqrt(d) + log(n)` and votes with its mean
   value. Keep the current query even when the route is reused.
4. Return the provisional result or spend another unit of effort.
   A caller can explicitly request more work. An automatic policy
   could look for a changing output, disagreement across branches,
   substantial remaining mass or a query unlike the last one.
5. If the original keys and values are retained, eventually all
   entries can be read exactly. For one fixed query and prefix
   this recovers dense attention. Earlier approximate layers may
   already have produced different queries, keys and values.
   Recovering a full model prediction may require recomputing
   the earlier states too.

An implementation can retain the running numerator and denominator
of the weighted average. Remove the old group's contribution and
add its children with a common, numerically stable scale. Recompute
periodically to control cancellation. This incremental normalization
is a proposal. Our first software reuses selection work and scores
the current partition afresh.

**A possible failure.** A key aligned almost perfectly with the new
query can be hidden in a large group with an unremarkable average.
A stable answer at two successive budgets may still be wrong.
Try estimating a bound on the best hidden score or reserving a small
part of the budget for sampling overlooked branches. Include a
forced full pass to measure how often a stopping rule misses an
important correction.

## 2. Merge uneventful history and keep the unusual parts

[The white-ceiling experiment](LONG_CONTEXT.md#still-scenes-and-rare-changes)
specifies the video tests. A few implementation choices are worth
keeping separate.

| Candidate | What stays available | What could go wrong |
|---|---|---|
| Prune a quiet subtree | A mean, count, interval and dispersion bound | A single bright pixel can disappear in an average |
| Keep exceptions | A representative plus distinct leaves and their timestamps | Accumulated small changes can look like stillness |
| Share similar leaves across branches | A common payload and a separate occurrence list | Positions, order, recency or multiplicity can be lost |
| Keep an archive | Summaries nearby and exact leaves retrievable on demand | Moving data can cost more than computing with it |

Do the first test with known keys and values, including a repeated
key with different values. If all visible effective keys and biases
agree, the count-weighted mean gives the exact vote for any query.
For nearby keys the error depends on the query. In video, check
the representation after the encoder and positional processing.
Similar-looking patches may play very different roles.

Then show noisy stillness, a single-frame event, a slow change and
a recurring event. Ask for location, order and count after a delay.
First prove that the full reader and the visual encoder preserved
the event. Measure false positives on a completely blank scene.
Charge the tree, references, counts, timestamps and exception list
against storage. Record bytes transferred and time separately.

### When a phrase occurs twice

**Decision, 29 December 2026.** Keep duplicate summaries as
separate entries. Each occurrence keeps its own address and vote.
Defer content sharing and merging.

In the [Key reader](llm-fundamentals/dev/branch_tree.py), location
determines the group. For example, a query in block 16 sees its
causal prefix and block 15 directly. Going back, the older groups
are block 14, blocks 12–13, blocks 8–11 and blocks 0–7. Two copies
of a phrase in blocks 13 and 14 enter different groups. Copies in
12 and 13 compete in the same group. An older entry can change
groups as the query moves. Each group contributes one selected
key/value pair and a mean of the rest per head.

The same level can contain equal vectors at different addresses.
There is no uniqueness test or shared entry. A query in Key sees
one older interval per nonempty distance level. In the
[learned codec](llm-fundamentals/00198-summary-recursive/README.md)
eight siblings have separate ordered slots. In both designs
position, earlier text and the rest of the group can give the same
words different vectors. Equal averages can also hide different
children. Sharing an average must retain both routes to the leaves.

### Learned summaries as messages

[Can a memory become a language?](LEARNED_SUMMARIES.md) proposes
replacing the average with a trainable encoder over ordered latent
tokens. Compare reconstruction, delayed recall and a separate
recipient's ability to act on a short message.

## 3. An inexpensive way to try algorithms

Capture a pretrained reader's queries, keys, values and native head
outputs once. A saved full matrix supplies ground truth for known
positions. A new query still needs the keys, and predicting its
result requires the values. A genuinely new piece of text also
needs a source for its query and prefix states.

The [NumPy replay guide](ATTENTION_REPLAY.md#increase-a-querys-budget)
and [interactive example](/home/user/data/research/llm-fundamentals/exp_00182/001_budget/comparison.html)
let us change search and compression without running a Transformer.
A separate complete-reader test is necessary before claiming better
language quality. Use questions where changing one distant detail
changes the correct answer, with order and surface cues balanced.

## 4. What survived the first tests

| Evidence | Working conclusion |
|---|---|
| [F178](llm-fundamentals/00178-attention-replay/README.md) and [F179](llm-fundamentals/00179-attention-sharing/README.md) | Reuse addresses cautiously. Even neighboring queries need fresh weights. |
| [F180](llm-fundamentals/00180-search-tiled/README.md) | Eight groups per skipped region improved prediction on both starts. The advantage of choosing branches by query varied. |
| [F181](llm-fundamentals/00181-search-speed/README.md) | A small prompt speed gain at 32K came with worse 8K loss and more memory. |
| [F182](llm-fundamentals/00182-attention-budget/README.md) | A query really can spend more and recover full attention. Individual errors sometimes increased along the way. Fine branch priorities missed the target. |
| [F183](llm-fundamentals/00183-attention-allocate/README.md) | Early diagnostics gave only small gains when four heads shared 64 leaves. A good fixed split remains an important control. |

**Open question.** Can a predictor recognize the few questions that
need a much larger total budget? Sharing one fixed amount among
heads and varying total effort across questions are different tests.
Compare against equal average work, the same worst-case deadline and
a strong fixed policy. Score the rare, hard cases separately from
ordinary text. Better reconstruction alone does not prove better
reasoning.

## Defer some merges until idle time

**User proposal, December 29.** Preserve incoming tokens when
writing a refined summary would compete with live prediction. Give
maintenance a separate credit budget and allow full reads when
warranted. Target O(n log n) routine work over n arrivals. Keep
a fallback for long busy periods. Record space and service costs
as well as accuracy. See the [five-priority study](TREE_RESEARCH.md#separate-foreground-reads-and-background-maintenance).

### When it is safe to wait

[F203](llm-fundamentals/00203-attention-idle/README.md) gave incoming
observations cheap chronological means. Waiting for eight-packet gaps
to preserve outliers saved 33.75% of modeled foreground arithmetic at
1.72× peak storage. A six-packet service limit left 14 packets to drain.
The final answers after draining matched immediate work. One full read
from raw storage recovered the exact saved query. Both immediate and
delayed outlier summaries lost to simply keeping the means on late
queries. Measure that cheaper baseline before paying for maintenance.

### Which details are still available?

[F205](llm-fundamentals/00205-exception-budget/README.md) used
a shared pool of eight slots across eight regions. With two relevant
items per active region and larger distractors elsewhere, query
selection gave 64/64 versus zero with a fixed allocation. On text,
only 41 and 67 of the 132 strongest old attention peaks survived
into the two-candidate bank. Query selection already used every
available peak at a fixed allocation. Measure candidate survival
before optimizing which survivors get read.

### Can one question borrow from an earlier one?

[F206](llm-fundamentals/00206-attention-credit/README.md) allocated
exactly the same total work as fixed Time8, with no negative balances.
All queries began with four groups, then a quarter upgraded to 16.
Disagreement raised overall RMS by 3.24% and 3.29%. Even choosing
the most useful upgrade inside every group of four retrospectively
lost overall. The occasional full read worked, but its peak cost
was 13.55 times the fixed peak. Keep that option separate from the
routine policy and count the decisions it displaces.

### Does grouping by similarity help?

[F207](llm-fundamentals/00207-attention-content/README.md)
tested four balanced splits on the widest coordinate. Key grouping
beat random and lowered the 95th percentile, but its late aggregate
error exceeded consecutive means by 1.51% and 0.44% in two starts.
Keep both measures when evaluating a background compressor.

### Which intervals should get more detail?

[F208](llm-fundamentals/00208-attention-menu/README.md) redistributed
the same number of chronological groups inside each query. A rule
chosen per head on validation cut report error 3.52% and 3.38%
against Time8 at the same charged cost. Prioritizing by interval
width after the common search already saved 2.90% and 2.80%.
Keep width alone and key score alone as controls. The richer choice
missed the 1% advantage required over each.

### Can a group change its answer for a new query?

[F209](llm-fundamentals/00209-attention-moments/README.md)
stored projected key–value covariances inside 16 temporal groups.
Two directions lowered late head error by 3.05% and 3.10% versus
Time16. Even Time32 gave lower pooled error at slightly less peak
memory. At comparable total arithmetic, Time128 kept error lower
on both starts. Compare more groups before adding statistics to
each one. Check P99 too. On the second start P95 improved against
Time16 while the most extreme errors grew.

### What if the caller can ask for detail?

[F212](llm-fundamentals/00212-prompt-retry/README.md) allowed
four exact reads per layer beginning at a specified question.
The F189 searchable reader moved from 91 and 93 medium pairs
to 95 and 99. A severely cropped local reader rose from zero to
97 and 99. Charging four equally sized reads 64 queries earlier
did not help. This requires retained K/V and an explicit request.
A request per position would be quadratic.

### Can the rule improve language modeling?

[F211](llm-fundamentals/00211-menu-transfer/README.md)
inserted the rules into the frozen F157 readers. Transferring
a separate width schedule per head gained 0.0040 and 0.0067
bits/byte. Only the latter cleared the 0.005 target. The simpler
rule to prioritize short intervals in early layers lost, and
the extra query cue failed to beat width alone reliably. Measure
both attention errors and final prediction loss.

### Timing a read from the input

[F216](llm-fundamentals/00216-prompt-auto/README.md) tried three
exact queries after an observed capital. A strictly local reader
went from zero to 88 and 93 medium pairs. Delaying one more byte
gave 12 and 9. Ordinary text got worse by 0.024 and 0.030 bits
per byte. Of 832 bursts on 32 passages, 704 landed in the first
quarter and none in the last. A logarithmic spending limit alone
cannot ensure a timely read.

### When the source is late too

[F217](llm-fundamentals/00217-prompt-shift/README.md) moved both
mentions 6,144 bytes later, keeping their distance and alignment.
Local Ask dropped from 97 and 99 medium pairs to 11 and 23.
Search already kept 119 and 118 without a request. Dense improved
dramatically at the longer gaps. Compare a phase change alone
and a real prefix before attributing that change to stored evidence.

### Read the raw keys once the lower layers have finished

[F219](llm-fundamentals/00219-native-retry/README.md) froze
the two models trained with Key. They kept 13 and 14 medium
name pairs. Exact attention for a requested four queries in
every layer gave 90 and 89, while increasing the cost of the
correct name. Reopening just the final layer gave 110 and 107,
reducing that cost to 2.46 and 2.37 bits. Limiting the final
layer to the last 640 keys kept those counts but hurt far recall.
These are supplied request times and mostly early evidence.

### More keys can make the requested answer worse

[F224](llm-fundamentals/00224-last-retry/README.md) repeated
the requested four queries near the end of an 8K input. Opening
the entire last layer for those queries gave only 13 and 17
medium pairs against 110 and 107 near the start. Limiting each
read to 640 recent keys kept 68 and 85. Late far recall with
the full request reached 14 and 19, against 107 and 105 for
Dense. The correct spelling also got less likely than with
ordinary Key at both gaps. The number of queries is cheap.
The larger set of keys changes what those queries retrieve.

### Keep the local answer available

[F225](llm-fundamentals/00225-bridge-retry/README.md) gave the
wider trained layer four full reads at a known question time.
After 6,144 bytes of real history, far recall rose from zero
to 36 and 25 pairs, short of Dense at 107 and 105. Medium
recall collapsed from 125 and 121 to 27 and 25. The operation
added only 32,768 slots per head. Most of the lost answers had
already been correct. A possible next intervention is to preserve
the local result and let a separate remote read compete for a
small share of the output. Evaluate both gaps under the same rule.

### A small fixed contribution keeps the local behavior

[F226](llm-fundamentals/00226-bridge-blend/README.md) mixed
the two saved distributions at each predicted letter. Only 10%
from the full read kept 121 and 119 of 128 medium pairs but
recovered two and one far. Raising its share to 50% got 14 far
on each start and lost 35 and 54 medium wins in aggregate.
Even swapping the old context of the full reader lowered mean
correct far spelling cost. Paired wins matter here.
