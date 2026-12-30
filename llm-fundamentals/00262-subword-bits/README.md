# F262 · Can a three-byte message avoid collapse?

**Complete · Passed** · [Plan](../tasks/00250-subword-bits.md)
· [Model and driver](../dev/subword_bits.py) · [Tests](../dev/test_subword_bits.py)
· [CPU audit](../dev/audit262.py) · Source `9168bb30` · `exp/00262`
· [Verified results](/home/user/data/research/llm-fundamentals/exp_00262/001_bits/verified.json)

**All three discrete models transmitted useful information.** The strongest,
Spread, recovered 52.81% of subwords from two 12-bit symbols. Replacing
the pair with one from a different span reduced accuracy to 1.76%.
Exact recovery of all eight IDs remained difficult at 6.25% of spans.

## The matched 5,000-update comparison

[F259 Hard](../00259-subword-slots/README.md) stopped after 5,000
updates with one pair for every input. We reproduced its training
starts and rates through that same checkpoint, using seed 2591, the
same initial weights and the same RTX 3090. The four rows below
score the same 2,048 validation spans at that point. The shuffled
column replaces both slots with the pair half a panel away.

| Model | Correct IDs | Shuffled | Distinct pairs | Largest pair share |
|---|---:|---:|---:|---:|
| F259 Hard | 7.21% | 7.21% | 1 | 100% |
| Direct | 35.38% | 1.79% | 1,912 | 0.54% |
| Spread | 50.41% | 1.40% | 2,006 | 0.49% |
| Bits | 45.05% | 1.67% | 1,993 | 0.49% |

The improvement was already present before any extra training.
Direct and Spread even selected exactly the same initial messages
as Hard on the setup batch. All three new runs continued to 10,000
updates. None met the stop condition of over 95% mass on one pair
and under one point of benefit from the message at both 2k and 5k.
The terminal report comparison below uses those longer runs.

## What changed

Each model used one four-layer, width-256 causal Transformer for
both encoding and decoding. Two learned requests followed eight
[F257](../00257-subword-corpus/README.md) text IDs. The decoder
received only two selected messages and eight position queries,
with no source states or preceding answers. Both training and
evaluation sent the actual hard choices. Each pair occupied three
bytes packed little-endian, compared with 16 bytes for the eight
uint16 source IDs. These sizes exclude the shared model weights.

- **Direct** kept Hard's nearest normalized code and straight-through
  gradient to the writer. Decoder gradients trained the selected
  code rows directly. This removed Hard's codebook and commitment
  losses together.
- **Spread** added a penalty to Direct. For each slot we multiplied
  cosine scores by 32, applied softmax, averaged across the batch
  and measured KL divergence from uniform in nats. The loss added
  0.1 times the mean divergence across slots. Only the winning IDs
  entered the decoder.
- **Bits** used the signs of the first 12 request components to
  select a normalized signed sum of 12 learned basis vectors. The
  backward pass used the derivative of `tanh(16x)`. The remaining
  4,084 code rows were unused. This changed both the number of active
  parameters and the gradient estimator.

All models trained on the same 10,000 batches of 256 randomly
sampled eight-ID spans, 20.48 million training positions each. We
used the [F259 training loop](../dev/subword_slots.py), BF16 autocast,
AdamW, gradient clipping at one, 400 warmup steps to 0.0005 and
cosine decay to 0.00005. Validation used stride 60. The final
checkpoint determined the result.

| Model | Validation at 500 | 2k | 10k | Training including validation |
|---|---:|---:|---:|---:|
| Direct | 27.72% | 34.29% | 35.61% | 108.25 s |
| Spread | 37.25% | 48.97% | 51.98% | 112.04 s |
| Bits | 36.84% | 42.60% | 47.13% | 107.05 s |

## Report results

The open report panel has 16,384 disjoint spans starting every 120
subwords. Accuracy counts the highest scoring ID at each of 131,072
positions. Bits per ID measures the model's loss on the correct text.
Exact recovery requires all eight choices to match.

| Model | Bits per ID | Correct IDs | Accuracy | Exact spans | Exact rate |
|---|---:|---:|---:|---:|---:|
| Direct | 4.776 | 47,457 | 36.21% | 453 | 2.76% |
| Spread | 3.429 | 69,223 | 52.81% | 1,024 | 6.25% |
| Bits | 3.906 | 61,773 | 47.13% | 624 | 3.81% |

To pass, an arm needed a drop of at least ten percentage points
when replacing both slots and at least two points when replacing
either alone. The most common pair could cover at most 5% of
inputs. All three passed. The table gives accuracy against the
original text after each intervention. Replacements came from
8,192 rows away. Reversal exchanged the two slots in the same span.

| Model | Replace both | Replace first | Replace second | Reverse | Largest pair share |
|---|---:|---:|---:|---:|---:|
| Direct | 2.23% | 13.03% | 13.18% | 1.85% | 0.421% |
| Spread | 1.76% | 22.95% | 22.65% | 1.20% | 0.403% |
| Bits | 1.89% | 19.57% | 19.03% | 1.25% | 0.415% |

The slots had different roles. Replacing Spread's first slot left
3.50% correct at positions 1–4 and 42.40% at positions 5–8.
Replacing its second left 42.29% and 3.01%. Bits showed the opposite
assignment, with 36.28% and 2.86% after replacing slot one. Like
F259's continuous Vector, Bits relied more on its first slot for
the later positions. Unlike Vector, Bits lost almost all recovery
when the decoder received the slots in reverse order.

### Code usage and collisions

Adding the usage penalty increased the number of distinct winning
IDs from 262 to 4,080 and accuracy by 16.61 percentage points.
Bits used 3,748 different addresses with only 12 basis vectors.
Ranks are participation ratios of the centered decoded vectors.

| Model | IDs used per slot | IDs in either slot | Effective ranks | Pairs | Pair entropy, bits |
|---|---:|---:|---:|---:|---:|
| Direct | 262 / 262 | 262 | 27.62 / 27.61 | 11,675 | 13.221 |
| Spread | 3,946 / 3,939 | 4,080 | 28.74 / 28.95 | 15,678 | 13.829 |
| Bits | 3,313 / 3,308 | 3,748 | 11.52 / 11.53 | 15,484 | 13.797 |

There were 15,829 distinct inputs and 555 repeat occurrences.
No identical input produced different pairs. An ambiguous pair
represents at least two distinct inputs. The ceiling assigns each
pair its most frequent source in this specific panel.

| Model | Ambiguous pairs | Rows using them | Exact ceiling | Actual exact, counting each input once |
|---|---:|---:|---:|---:|
| Direct | 2,720 | 7,295 | 74.40% | 51 / 15,829 (0.32%) |
| Spread | 139 | 330 | 99.07% | 510 / 15,829 (3.22%) |
| Bits | 278 | 870 | 97.87% | 167 / 15,829 (1.06%) |

The last column is an exploratory recount. Common repeated spans
accounted for 514 of Spread's 1,024 exact recoveries beyond their
first occurrences. The 99.07% ceiling assumes access to this
panel's answers. It cannot predict recovery on new text. With
almost 17 million possible pairs, a code can easily distinguish
these inputs without making their constituent words easy to recover.

### Fixed examples

These are the first two F259 report rows and their two donors.
Quoted text preserves leading spaces and shows a newline as `\n`.
Every model reproduced row 0 exactly. Substitutions on the other
rows illustrate the remaining loss.

| Row | Source | Direct | Spread | Bits |
|---|---|---|---|---|
| 0 | `'Once upon a time, in a small'` | Same | Same | Same |
| 1 | `' with the scarf. At the end of'` | `' of a fun. and the other and'` | `' with a carrot.. The little girl'` | `' with the cake. In the end of'` |
| 8,192 | `' his way to school one day. He'` | `' her mom to to outside. One day'` | `' toy came around from all day.\n'` | `' a way to the the.. He'` |
| 8,193 | `' was a tall flower with pretty petals,'` | `'. The big was with the toys.'` | `' was very pretty and with her.\n'` | `' was a big full with many fun.'` |

## Verification and limits

All eight [setup gates](../tasks/00250-subword-bits.json) passed.
The checks covered the original collapse, matched starts and rates,
all 4,096 packed IDs and lookups, uniform and concentrated usage
costs, and identical decoding after source erasure. Writer, reader
and active code parameters received gradients. The unused Bits
rows had zero gradient. Zero-rate updates left the weights unchanged
and positive-rate updates moved them. Three CPU tests and both
shared test runs passed.

Fresh reloads reproduced the payloads and choices exactly. Maximum
loss disagreement was 0.00000382 bits in every model, below the
0.00001 limit. The CPU audit reconstructed the training schedule,
checked the messages and decoded outputs, recounted collisions and
confirmed all three decisions using integer counts.

This single-seed screen supports trying Spread first when three
bytes are required. The two 1,024-byte continuous channels in F259
recovered about 98% of entire spans, far above these discrete
results. Before stacking levels, check recovery of uncommon details
and repeat the comparison from another start. This test leaves
semantic organization, recursive recovery and transfer open.
The closed exam stayed sealed.

## Reproduce

Use the [Makefile](Makefile) from this directory with the archived
F257 and F259 inputs, PyTorch 2.10.0+cu128 and NumPy 2.4.2. The
3090 was device 0 in PCI bus order.

```sh
export CUDA_VISIBLE_DEVICES=0
export F257="$HOME/data/research/llm-fundamentals/exp_00257/001_corpus"
export F259="$HOME/data/research/llm-fundamentals/exp_00259/001_slots"
export OUT=$(mktemp -d)
make test preflight
```

Check `$OUT/setup.json` against the registered gates before continuing.

```sh
make run
make verify
cmp "$OUT/scores.json" "$OUT/verified.json"
```

Verification includes the CPU audit. For just the archived recount use
`make audit OUT="$HOME/data/research/llm-fundamentals/exp_00262/001_bits"`.
