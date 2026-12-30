# F259 · What fits in two slots?

**Complete · Negative** · [Plan](../tasks/00247-subword-slots.md)
· [Codec](../dev/subword_codec.py) · [Driver](../dev/subword_slots.py)
· [Tests](../dev/test_subword_slots.py) · [CPU audit](../dev/audit259.py)
· Source `782911a9` · `exp/00259`
· [Verified results](/home/user/data/research/llm-fundamentals/exp_00259/001_slots/verified.json)

**Two continuous messages recovered nearly 98% of eight-subword spans exactly.**
The learned requests divided the words between them in reverse chronological
order. The decoder could still read them after they traded places.
The discrete model sent the same pair for every validation span by
the first check after training began. That failure decided the
combined test.

## Reconstruction and decision

We scored 16,384 disjoint spans from the open [F257](../00257-subword-corpus/README.md)
TinyStories report stream. Row `i` starts at subword `120*i`. Each
prediction is the highest scoring text ID. Bits measure average loss
per subword. Exact recovery requires all eight choices to match.

| Message | Bytes | Bits | Correct IDs out of 131,072 | Accuracy | Exact spans | Exact rate | Replace both | Reverse slots |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Mean | 1,024 | 0.04184 | 130,727 | 99.737% | 16,072 | 98.096% | 1.495% | 1.630% |
| Vector | 1,024 | 0.04226 | 130,706 | 99.721% | 16,050 | 97.961% | 1.492% | 99.715% |
| Hard | 3 | 8.39960 | 9,408 | 7.178% | 0 | 0% | 7.178% | 7.178% |

The last two columns score against the original IDs. Replacement
uses the message from 8,192 rows away, wrapping around the panel.
Reversal exchanges the two original slots without changing their contents.

A useful channel had to lose at least 10 percentage points under
whole-message replacement. To credit both slots, replacing either
alone had to cost at least two points. Vector lost 98.23 points with
both replaced and 49.12 with either one. Mean lost 98.24, 49.11 and
49.13 points respectively. Vector finished 0.016 points below Mean,
missing the required two-point advantage. Hard lost zero points and
exceeded the 95% single-pair collapse threshold. The primary test
required both Vector slots to contribute and Hard to be useful
without collapsing.

## Which words did each slot carry?

Replacing one slot at a time gave about 50.6% overall accuracy in
both continuous models. Looking at the eight positions separately
revealed opposite assignments. Entries are percent correct against
the original text. Slot numbers refer to writer order.

| Model and intervention | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Mean intact | 99.71 | 99.73 | 99.70 | 99.77 | 99.76 | 99.71 | 99.73 | 99.79 |
| Mean replace slot 1 | 1.37 | 1.65 | 1.52 | 1.50 | 99.75 | 99.71 | 99.73 | 99.78 |
| Mean replace slot 2 | 99.72 | 99.73 | 99.69 | 99.77 | 1.57 | 1.68 | 1.43 | 1.22 |
| Mean reverse | 1.15 | 0.80 | 1.04 | 1.03 | 4.72 | 1.39 | 1.26 | 1.65 |
| Vector intact | 99.68 | 99.73 | 99.69 | 99.79 | 99.74 | 99.68 | 99.69 | 99.77 |
| Vector replace slot 1 | 99.68 | 99.72 | 99.69 | 99.79 | 1.59 | 1.68 | 1.43 | 1.21 |
| Vector replace slot 2 | 1.37 | 1.65 | 1.51 | 1.50 | 99.63 | 99.68 | 99.70 | 99.77 |
| Vector reverse | 99.66 | 99.71 | 99.69 | 99.79 | 99.74 | 99.68 | 99.69 | 99.77 |
| Hard, all five conditions | 7.16 | 7.09 | 7.42 | 7.57 | 7.06 | 6.65 | 7.51 | 6.97 |

**Vector used its first request for positions 5–8 and its second for
positions 1–4.** Reversing the slots changed only 29 of 131,072
top choices. This is consistent with the decoder recognizing which
half a message represents from the message itself. It leaves open
how the decoder makes that distinction and whether another start
would assign the same roles.

Two exploratory recounts used saved predictions. With one Vector
slot replaced, the affected four positions matched the corresponding
donor IDs 99.69% of the time for slot 1 and 99.72% for slot 2.
With Mean reversed, scoring against the source with its two four-ID
halves exchanged gave 97.01% token accuracy and 13,246 exact spans.
These checks distinguish copying from the donor or changing order
from a general failure to decode.

### Fixed examples

The first two report rows and their donors are shown verbatim between
quotes, including spaces before words. Every intact continuous decode
matched its source. Hard returned `'........'` throughout the panel,
choosing ID 13 at each position.

| Input or decode | Row 0 | Row 1 |
|---|---|---|
| Source | `'Once upon a time, in a small'` | `' with the scarf. At the end of'` |
| Donor, rows 8,192 and 8,193 | `' his way to school one day. He'` | `' was a tall flower with pretty petals,'` |
| Vector replace slot 1 | `'Once upon a time one day. He'` | `' with the scarf. with pretty petals,'` |
| Vector replace slot 2 | `' his way to school, in a small'` | `' was a tall flower At the end of'` |
| Vector reverse | `'Once upon a time, in a small'` | `' with the scarf. At the end of'` |
| Mean reverse | `', in a smallOnce upon a time'` | `' At the end of with the scarf.'` |

## Collapse and capacity

The source panel contained 15,829 distinct spans and 555 repeat
occurrences. Each distinct span produced a single pair. The two
continuous models had no collisions between different sources on
this panel. Hard used just two of the 4,096 code rows, always in
the same order, `(2538, 975)`. Even an optimal lookup from that
pair to the most frequent complete span could recover only 66 of
16,384 rows (0.403%). This empirical ceiling counts the most frequent
source for each distinct payload.

| Model | Distinct pairs | Largest share | Pair entropy, bits | Unique messages per slot | Slot entropies, bits | Effective ranks |
|---|---:|---:|---:|---:|---:|---:|
| Mean | 15,829 | 0.403% | 13.850 | 14,188 / 15,829 | 13.497 / 13.850 | 43.84 / 43.53 |
| Vector | 15,829 | 0.403% | 13.850 | 15,829 / 15,829 | 13.850 / 13.850 | 47.31 / 47.51 |
| Hard | 1 | 100% | 0 | 1 / 1 | 0 / 0 | 0 / 0 |

Ranks use the participation ratio of centered decoded vectors, with
zero for a constant slot. Both Vector slots individually distinguished
all distinct inputs by their exact bytes. The replacement test shows
which information the reader used. It cannot prove that a slot
contained only four words. The measured entropies describe this finite
panel. Two FP16 vectors occupy 64 times the original 16 bytes of
eight uint16 IDs. Only Hard reduced stored bytes here, excluding
shared model parameters.

## Training and stop

Each model started afresh from identical seed 2591 weights. The
[F258 architecture](../dev/subword_model.py) has four causal layers,
width 256 and four heads. Each model shared its own Transformer
between writing and reading. Eight text IDs preceded two learned
requests. Mean pooled the contextual states at positions 1–4 and
5–8 separately. Vector used the two request outputs. Both sent
normalized vectors rounded to FP16 during training and evaluation.
Hard chose the nearest normalized dictionary row by FP32 dot product
per request and packed the two 12-bit indices into three little-endian
bytes. It used straight-through writer gradients, a squared distance
update for the codes and a 0.25 commitment term, without code
replacement or entropy regularization.

The reader scaled the two vectors by 0.32 and appended eight learned
position queries. Its tied 10,000-way readout predicted each original
ID without access to source states, previous answers or outside text.
All models used the same random starts for batches of 256 spans,
AdamW, gradient clipping at one, BF16 autocast and 400 warmup steps
to 0.0005 followed by cosine decay toward 0.00005 at 10k.

Validation accuracy on 2,048 fixed spans at stride 60 is shown below.
Times include validation on the RTX 3090.

| Model | Initial | 500 | 2k | 5k | 10k | Updates | Seconds |
|---|---:|---:|---:|---:|---:|---:|---:|
| Mean | 0.018% | 88.092% | 99.261% | 99.695% | 99.823% | 10,000 | 104.09 |
| Vector | 0% | 94.092% | 99.335% | 99.695% | 99.799% | 10,000 | 105.29 |
| Hard | 0.006% | 7.214% | 7.214% | 7.214% | — | 5,000 | 54.42 |

Hard started with 1,722 validation pairs. At 500, 2k and 5k it
used one pair. At both required checkpoints, 2k and 5k, that pair
covered over 95% of rows and replacement cost less than one point.
The registered stop ended Hard at 10.24 million training IDs versus
20.48 million for each continuous model. We used the final weights
in each case. A later recovery was never tested.

## Checks and limits

All nine [setup gates](../tasks/00247-subword-slots.json) passed.
The identity path preserved 2,048 IDs and a changed byte triggered
a digest mismatch. For all models, erasing the source after serialization
left the decode unchanged and editing a suffix left the first four
text states unchanged. All 512 checked Hard choices survived packing
and returned the selected dictionary rows. Text and position parameters
received gradients, both request-based models had gradients in their
request slice and only Hard had a code gradient. Two batches per
model checked parameter changes at zero and positive learning rates.
Three CPU channel tests and both shared test runs passed.

Fresh reloads reproduced the saved messages and choices exactly.
Independent loss reductions agreed within 0.00000763 bits for Mean
and Vector and 0.00000382 for Hard, below the 0.00001 limit. The CPU
audit reconstructed the schedule and report IDs, checked serialization,
recounted hits and collision ceilings and confirmed the negative decision.

This one-seed, one-level reconstruction task leaves recursive unpacking,
semantic neighborhoods and utility for next-token prediction open.
For a discrete follow-up, check that the dictionary stays active and
that replacing messages hurts accuracy before adding more levels.
The closed exam stayed sealed.

## Reproduce

Use the [Makefile](Makefile) from this experiment directory with the
verified F257 corpus, PyTorch 2.10.0+cu128 and NumPy 2.4.2. GPU 0
in PCI bus order was the 3090. Choose a fresh output directory.

```sh
export CUDA_VISIBLE_DEVICES=0
export F257="$HOME/data/research/llm-fundamentals/exp_00257/001_corpus"
export OUT=$(mktemp -d)
make test preflight
```

Check `$OUT/setup.json` against the registered gates before continuing.

```sh
make run
make verify
cmp "$OUT/scores.json" "$OUT/verified.json"
```

The verification target also runs the CPU audit. To recount the
archived result alone, run the following from the same directory.

```sh
make audit OUT="$HOME/data/research/llm-fundamentals/exp_00259/001_slots"
```
