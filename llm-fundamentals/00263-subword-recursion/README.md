# F263 · How much survives three rounds of merging?

**Complete · Both passed** · [Plan](../tasks/00251-subword-recursion.md)
· [Tree](../dev/subword_tree.py) · [Driver](../dev/subword_recursion.py)
· [Tests](../dev/test_subword_recursion.py) · [CPU audit](../dev/audit263.py)
· Source `4a3172ac` · `exp/00263`
· [Verified measurements](/home/user/data/research/llm-fundamentals/exp_00263/001_recursive/verified.json)

**A two-vector root could reconstruct 64 subwords.** Contextual
averaging recovered 98.28% of tokens and 1,023 of 2,048 complete
passages. The learned request outputs recovered 95.38% of tokens
and 301 complete passages. Both used eight times as many bytes
as the 64 stored uint16 IDs. This is a reduction in the sequence
length a subsequent model would see. It does not save storage.

## One shared Transformer per arm

Start with the two [F259](../00259-subword-slots/README.md) models.
Each writes eight consecutive subwords into two FP16 vectors. Feed
two consecutive messages to the same Transformer to produce another
two vectors. Repeat to cover 16, 32 and 64 IDs. Mean averages the
contextual outputs for each half. Vector reads the outputs at two
extra request positions. Each output is a unit vector of 256 numbers
rounded to FP16. Every saved pair costs 1,024 bytes.

On the way down, four expansion queries predict the two child pairs.
Repeat to the leaves and use the text reader. Expansion sees only
the serialized message and the level. The same Transformer weights
serve both directions and all levels. A child-matching loss supplements
the four text losses during training.

## From a saved root to all its words

Every row tests the same 131,072 held-out subwords, grouped into
spans of the indicated length. A leaf is an intact eight-ID block.
Bits are mean cross-entropy per predicted subword.

| Writer | Span | Correct IDs | Exact leaves | Whole span | Bits | Replace first slot | Replace second | Replace both |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Mean | 8 | 99.30% | 95.06% | 95.06% | 0.093 | 49.37% | 50.39% | 1.39% |
| Mean | 16 | 99.28% | 94.94% | 90.65% | 0.097 | 50.29% | 50.38% | 1.39% |
| Mean | 32 | 99.19% | 94.40% | 82.52% | 0.111 | 50.33% | 50.25% | 1.38% |
| Mean | 64 | 98.28% | 88.87% | 49.95% | 0.188 | 49.84% | 49.83% | 1.39% |
| Vector | 8 | 99.20% | 94.34% | 94.34% | 0.108 | 50.33% | 48.69% | 1.39% |
| Vector | 16 | 99.12% | 93.87% | 88.70% | 0.120 | 24.95% | 74.48% | 1.39% |
| Vector | 32 | 98.64% | 91.16% | 72.78% | 0.166 | 37.33% | 60.51% | 1.39% |
| Vector | 64 | 95.38% | 74.90% | 14.70% | 0.382 | 29.86% | 64.23% | 1.39% |

Each replacement uses the corresponding slot from the span half
a panel away. Mean relies almost equally on both root slots.
Replacing Vector's first root slot damaged recovery more than
replacing its second. Both passed the 98%, 90%, 75%, 50% thresholds
by depth and the 30-point loss required on whole-message replacement.

### Does the reader lose which child goes where?

Mean cosine with the correct child is shown below. The first pair
of columns expands a fresh parent directly. The last pair starts
with only the 64-ID root and descends freely to the indicated child.

| Child covers | Mean direct | Vector direct | Mean from 64 | Vector from 64 |
|---|---:|---:|---:|---:|
| 32 | 0.9915 | 0.9852 | 0.9915 | 0.9852 |
| 16 | 0.9934 | 0.9903 | 0.9470 | 0.8949 |
| 8 | 0.9884 | 0.9794 | 0.8553 | 0.7226 |

Against the other child the final cosines from 64 were 0.6122 and
0.3499 respectively. In the final comparison Mean chose the right
child 16,383 times out of 16,384, Vector all 16,384. All other
levels were perfect for both. There were no ties. Detail degraded
more often than sibling identity.

### Four fixed examples

The first four report rows below show input text and **every** change
to reconstruct the respective 64-ID output. Positions start at one.
Line breaks are escaped. A leading space is part of a subword.

**Row 0**

`Once upon a time, in a small house, there lived a little girl named Sue. Sue had a pretty scarf. She loved her scarf very much. It was soft and gentle. She wore it every day.\nOne day, her friend Tim came to play. Tim saw the scarf and liked it too. He`

* Mean recovered all 64.
* Vector recovered all 64.

**Row 1**

` the picture. The bear agreed and gave the picture to the mouse. The mouse was so happy that he started to dance. Just then, the bear heard a loud noise coming from the other side of the forest. He ran to see what it was and found out that his friends were in trouble. The bear knew he`

* Mean recovered all 64.
* Vector recovered all 64.

**Row 2**

` the boatman and got into the boat. As they crossed the river, Lily saw the friendly dog wagging its tail. When they arrived on the other side, Lily ran to the dog and played with it.\nThe moral of the story is that if you need help, don't be afraid to ask. There are`

* Mean at 3 `'man'` → `' anymore'`
* Vector at 3 `'man'` → `' Her'`

**Row 3**

` ball and Stamp. They all played together until the sun went down. Then, they said goodbye and went to their homes, excited to play again the next day.\n\nOnce upon a time, there was a family who lived in a big house. They were very famous and lots of people knew them. The`

* Mean at 61 `' knew'` → `' in'`
* Vector at 3 `' St'` → `' Tiny'`, at 4 `'amp'` → `' happily'`, at 61 `' knew'` → `' how'`

## Training, checks and limits

Both writers used the same 30,000 batches of 32 blocks from the
F257 training split, seed 2631, AdamW peaking at 0.00025. Mean root
validation reached 84.7% at 5k and 91.4% at 10k. Vector reached 71.3%
and 80.6%. Neither triggered the 10k stop. All checkpoints are in the
score file. RTX 4090 training took about 629 and 635 seconds.

The [setup checks](../tasks/00251-subword-recursion.json) confirmed
the starting readers, suffix isolation, exact splits versus damaged
order, gradients, fresh updates and identical FP16 messages after
erasing sources. Fresh checkpoint loads reproduced all greedy choices
and met the loss tolerance. The independent recount, local tests and
both shared suites passed. The closed exam stayed sealed.

This compares two full training histories at one seed. It cannot
separate architecture from initialization. Position compression and
source recovery say little about semantic neighbors. Next, reduce the
number of transmitted bits and compare errors introduced at the root
with errors accumulated on every edge.

## Reproduce

Use the [Makefile](Makefile) with archived F257 and F259 inputs,
PyTorch 2.10.0+cu128 and NumPy 2.4.2.

```sh
export CUDA_VISIBLE_DEVICES=1
export OUT=$(mktemp -d)
make test preflight
```

Check the setup against the registered gates before continuing.

```sh
make run verify
cmp "$OUT/scores.json" "$OUT/verified.json"
```
