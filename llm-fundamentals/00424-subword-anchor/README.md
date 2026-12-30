# F424 · Keep the final subword separate and check the earlier embeddings

**Both tree comparisons missed. Permuting coordinates passed.**
· [Plan](../tasks/00412-subword-anchor.md)
· [Gates](../tasks/00412-subword-anchor.json)
· [Study](../dev/subword_anchor.py)
· [Messages](../dev/anchor_protocol.py)
· [Tests](../dev/test_subword_anchor.py)
· [CPU check](../dev/audit424.py)
· [Verified scores](/home/user/data/research/llm-fundamentals/exp_00424/001_anchor/verified.json)

**The last subword's position mattered. The table used to summarize
the previous 15 mattered too.** Separating the first subword instead
of the last cost 0.4229 bits per immediate target. Changing just
the embedding table averaged over the earlier text cost 0.2068
bits. Changing just the final ID's table cost 0.0352. The learned
tree improved when paired with the final ID. It still lost to a
simple average.

## Separate the two roles

Take 16 TinyStories subwords. Put a 256-component vector describing
the first 15 in one slot. Keep the last ID separately so we can look
up its embedding in the second slot. Unless specified otherwise,
a two-layer adapter maps both slots together to two new positions
for a frozen [F258](../00258-subword-dense/README.md) language model.
Train only this adapter to predict the next eight subwords, showing
each actual ID after predicting it. Each adapter trained for 4,096
steps on the same 262,144 windows in the same order, from the same
initial weights.

For a simple summary, average the first 15 input embeddings. Use the
reader's table **R** or the frozen [Split](../00354-subword-relative/README.md)
tree writer's table **W**. The first letter names the table used
for the mean. The second names the embedding table for the final ID.
Match each slot's RMS to the original RR using a fixed multiplier
from the first 4,096 training examples. Store adapter inputs as
FP16. Use [F418](../00418-subword-bridge/README.md)'s verified
RR (Pool), Last, Split and Full results. Replaying every RR score
reproduced those outputs exactly before fitting.

## What mattered to the reader?

The 8,192 open F348 stories are the same as in F418. Lower is
better for all columns except the last. The first column averages
the next eight subwords. The delayed test scores another eight
after seeing 16 actual subwords. In the last column, replace each
message with one from a different story that shares the same
final two IDs. The extra bits show what the reader used beyond
those IDs on the 4,441 eligible stories.

| Message | Next 8 | First only | Delayed | Extra bits after exchange |
|---|---:|---:|---:|---:|
| RR, original Pool | 3.7891 | 4.7100 | 2.9837 | 0.8903 |
| WR, writer mean | 3.9959 | 5.0687 | 3.0193 | 0.4801 |
| RW, writer final | 3.8243 | 4.8630 | 2.9831 | 0.8928 |
| WW | 4.0343 | 5.2003 | 3.0261 | 0.4840 |
| RR, permuted coordinates | 3.7878 | 4.7160 | 2.9825 | 0.8889 |
| RR, first ID separate | 4.2120 | 7.0602 | 2.9777 | 0.9118 |
| PoolDirect | **3.7798** | 4.6513 | 2.9845 | 0.8612 |
| Last, two recent embeddings | 4.0900 | 4.9427 | 3.0487 | 0 |
| Full, all 16 positions | 3.0628 | 3.1544 | 2.7667 | 1.9463 |

Using W for the earlier words cost 0.2068 [0.1988, 0.2147] bits
with the final ID embedded by R and 0.2100 [0.2018, 0.2180] with
it embedded by W. Using W for only the final ID cost 0.0352
[0.0289, 0.0416] with an R mean or 0.0384 [0.0328, 0.0439] with
a W mean.

Permuting both RR slots' 256 features in the same fixed way
saved 0.0012 [−0.0032, 0.0059] bits, within ±0.02. The trained
adapter handled a change of coordinates. This leaves open
whether averaging another independently trained **language**
model's table works as well. W came from a tree trained for
different purposes.

## Could a tree catch up with the literal ID available?

Create 8-ID leaves from subwords 1–8 and 8–15. Average the two
vectors returned by a merge into a single vector. Give the
recipient the literal final ID as in RR. Use Split for Tree and
the copying-only writer for CopyTree. Overlap instead averages
W embeddings for exactly those 16 inputs, counting ID eight
twice. Both Direct variants combine the two learned adapter
outputs into one normalized first position and give F258 the
unchanged literal embedding as the second position. This reduces
learned output capacity as well as protecting the last input.

| Message | Next 8 | First only | Delayed | Extra bits after exchange |
|---|---:|---:|---:|---:|
| Split, original pair for all 16 | 4.1946 | 5.6194 | 3.0427 | 0.4351 |
| CopyTree | 4.2325 | 5.5106 | 3.0499 | 0.0895 |
| Tree | 4.0869 | 5.2125 | 3.0334 | 0.3146 |
| TreeDirect | 4.0954 | 5.2054 | 3.0333 | 0.3034 |
| Overlap | 4.0106 | 5.1025 | 3.0207 | 0.4613 |

Tree saved 0.1077 [0.0972, 0.1185] bits over Split. It also
beat CopyTree by 0.1455 [0.1393, 0.1519]. It trailed Overlap
by 0.0763 [0.0697, 0.0826]. It lagged Pool by 0.2978
[0.2881, 0.3072], far outside the 0.02 allowance.

Even against Last, Tree saved just 0.0031 [−0.0071, 0.0132]
bits and lost 0.0175 [−0.0101, 0.0450] on the 1,053 stories
without a shared ID. Exchange still cost 0.3520 [0.3262, 0.3783]
on individual targets absent from both sources. TreeDirect
trailed Pool by 0.3063 [0.2959, 0.3164]. It also lost 0.0053
[−0.0054, 0.0161] against Last, while exchanging its message cost
0.3393 [0.3156, 0.3641] on targets absent from both sources.

Intervals use 5,000 paired resamples by story or by matched
ending group. This is one seed on reused open text. Averaging
both halves can discard information a different reader might
recover. The two-position protocol can store 512 summary bytes
and two literal bytes with the tables available. All 16 IDs fit
in just 28 packed bytes. We measured no speed advantage.

## Reproduction

Use source `5aabaafc` on a 4090 with F418's archive and its
prerequisites. Choose a new `OUT`. Run `make test preflight`, check
admission, then `make run verify`. Both tree writers reconstructed
8,190 of 8,192 complete overlapping inputs before averaging, above
the 99% minimum. The one-vector average itself has no exact decoder
check. Qualification also tested position isolation, direct literal
identity, learner gradients, frozen state and delayed target timing.
The five CPU tests passed. A fresh process reopened all ten fits,
regenerated the training and test messages and reproduced all
output arrays. The CPU check separately recomputed costs, sample
logits, intervals and decisions. Both development suites passed.
The closed exam stayed sealed.
