# F428 · The message transferred after fitting a new adapter

**Two-way tolerance inconclusive. Unchanged adapters failed.**

Using another language model's mean with the usual adapter
cost **1.5498 bits per predicted subword** for reader A and
**1.4627** for B. Fitting a new adapter on each pairing reduced
those penalties to **0.0063** and **0.0170**. The second estimate
has a paired upper bound of 0.0223, just above the prespecified
0.02 allowance. Both adapted readers benefited from the foreign
summary even on targets absent from the original words.

[Plan](../tasks/00416-subword-peer.md)
· [Gates](../tasks/00416-subword-peer.json)
· [Study](../dev/subword_peer.py)
· [Protocol](../dev/peer_protocol.py)
· [Tests](../dev/test_subword_peer.py)
· [CPU audit](../dev/audit428.py)
· [Verified scores](/home/user/data/research/llm-fundamentals/exp_00428/001_peer/verified.json)

## Keep the reader fixed while changing the writer

Reader A is [F258](../00258-subword-dense/README.md). Reader B
started at seed 4281 instead of 2581 and saw the same 396,664,832
TinyStories targets in the same 48,421 updates. Each has four
causal layers, width 256, and a tied word table. After training,
freeze both.

Let A read a message. The first position holds the mean embedding
of 15 earlier subwords. The second holds the embedding of subword
16. **AA** takes both from A. **BA** changes just the mean to
one made by B. **WA** uses the input embeddings of the
[Split tree](../00354-subword-relative/README.md) instead.
The reader always uses its own embedding of the last ID in these
conditions. Match summary RMS using 4,096 training rows before
rounding to FP16. Train a fresh [F418 adapter](../00418-subword-bridge/README.md)
for each source and recipient, using the same 4,096 updates. To
measure compatibility without relearning, **SwapA** supplies BA
inputs to the original AA adapter unchanged. Repeat in the other
direction with B reading.

Also take [F424](../00424-subword-anchor/README.md)'s **Tree**
summary of the first 15 together with the final literal, and
F418's **Split** two-vector packet covering all 16. Reuse the
verified earlier scores on A. Train all corresponding adapters
for B. **Full** reads 16 literal IDs and **Tail** reads the last
two with no adapter.

## Predict the next eight subwords

Use the same 8,192 open stories as F418. Lower bits per subword
are better. Reveal each actual target after scoring it. The strict
column uses 1,053 stories with no ID shared by source and target.
Delayed scores eight more after 16 visible IDs. The final column
is the cost increase under exchange with a message ending in
the same two IDs, over 4,441 eligible stories.

| Recipient | Message | Next 8 | First only | Strict | Delayed | Extra bits after exchange |
|---|---|---:|---:|---:|---:|---:|
| A | AA | 3.7891 | 4.7100 | 4.0840 | 2.9837 | 0.8903 |
| A | BA | 3.7954 | 4.7111 | 4.0827 | 2.9892 | 0.8755 |
| A | SwapA | 5.3389 | 8.0822 | 5.5770 | 3.1913 | 0.0016 |
| A | WA | 3.9959 | 5.0687 | 4.2361 | 3.0193 | 0.4801 |
| A | Tree | 4.0869 | 5.2125 | 4.3152 | 3.0334 | 0.3146 |
| A | Split | 4.1946 | 5.6194 | 4.4374 | 3.0427 | 0.4351 |
| A | Full | 3.0628 | 3.1544 | 3.4904 | 2.7667 | 1.9463 |
| A | Tail | 4.2215 | 5.2083 | 4.4220 | 3.0494 | 0 |
| B | BB | 3.7837 | 4.7044 | 4.0820 | 2.9830 | 0.8794 |
| B | AB | 3.8007 | 4.7308 | 4.0861 | 2.9865 | 0.8475 |
| B | SwapB | 5.2464 | 7.8283 | 5.5482 | 3.1579 | −0.0148 |
| B | WB | 3.9939 | 5.0961 | 4.2261 | 3.0178 | 0.4683 |
| B | Tree | 4.0794 | 5.2099 | 4.2987 | 3.0292 | 0.3123 |
| B | Split | 4.1920 | 5.6038 | 4.4446 | 3.0395 | 0.4201 |
| B | Full | 3.0636 | 3.1389 | 3.4772 | 2.7649 | 1.9509 |
| B | Tail | 4.2124 | 5.1840 | 4.4320 | 3.0431 | 0 |

## How much did the other reader help?

| Comparison for fitted peer summaries | A reads B | B reads A |
|---|---:|---:|
| Cost over own | 0.0063 [0.0012, 0.0115] | 0.0170 [0.0117, 0.0223] |
| Savings over W mean | 0.2005 [0.1926, 0.2085] | 0.1932 [0.1856, 0.2010] |
| Savings over exchanging messages | 0.8755 [0.8394, 0.9104] | 0.8475 [0.8116, 0.8817] |
| Exchange, target absent from both | 0.9657 [0.9206, 1.0081] | 0.9246 [0.8800, 0.9666] |

Intervals use 5,000 paired draws by story or whole ending group.
The last row covers 24,799 targets. With the original adapters,
the exchanges cost just 0.0016 [−0.0116, 0.0147] and −0.0148
[−0.0331, 0.0025]. These readers lost accuracy and showed no
reliable benefit from the correctly associated message.

Even the better transferred messages were considerably worse than
Full. The experiment compares two initializations in one shared
tokenizer, corpus and training order. The adapter learned with over
a million examples counting repeats. No independent language emerged
in this test. A cheaper calibration using a short dictionary of word
pairs would help distinguish reusable geometry from a costly new
interface.

## Reader qualification

On 262,144 open text targets A scored 2.00464 bits per subword
and B 2.00638. B's Full and Tail costs differed from A by
+0.00079 and −0.00907 bits on the immediate test. All three
differences were under 0.05. Before fitting adapters, B's
Full beat exchanged sources by 4.7195 bits per ID on 512
pilot stories. Language training took 461.2 seconds and the
six adapter update loops took 73.6 seconds. These times omit
encoding and evaluation and are not speed comparisons.

## Reproduce

Use `711bfac5` with the F424 archive and its dependencies. Choose
a fresh `OUT` on an RTX 4090. Run `make test preflight`, check
admission, then `make run verify`. The caller can inspect
`qualification.json` for the second gate after B finishes language
training. It checks language quality and a disposable adapter
update for each new combination before fitting any adapters.
Four CPU tests, replay of B and the six adapters, and a separate
CPU check of schedules, costs, sample logits, intervals and
decisions passed. Both development suites passed. The closed
exam stayed sealed.
