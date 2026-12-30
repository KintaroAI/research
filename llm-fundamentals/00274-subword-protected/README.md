# F274 · Keeping the original leaf alphabet fixed

**Complete · Negative after 30k updates** · [Plan](../tasks/00262-subword-protected.md)
· [Model](../dev/subword_protected.py) · [Tests](../dev/test_subword_protected.py)
· [Audit](../dev/audit274.py) · Source `3e01da57` · `exp/00274`
· [Data](/home/user/data/research/llm-fundamentals/exp_00274/001_protected/verified.json)

**A protected leaf still read 93.90% of its eight IDs. Its parent
read just 17.00% of sixteen.** Among all paths starting above a
leaf, no complete child packet was recovered exactly. A single
64-ID root got 8.00% of subwords right. Keeping just one genuine
leaf and guessing the most frequent ID elsewhere reached 18.04%.

## What changed

[F272](../00272-subword-categorical/README.md) lost the original
[F264 G4](../00264-subword-rate/README.md) skill in joint training.
Here we froze its writer, text reader, token embeddings and dictionary.
A separate copy of the four blocks and final normalization learns
composition and expansion with trainable level and expansion rows.
The upper levels still share weights. Frozen text reading propagates
gradients to its input. Each edge still carries two slots, each with
four 12-bit indices. No original children are available when reading.

There were 9,923,840 resident parameters and 3,157,248 trainable.
This intervention fixes the leaf and changes sharing and capacity
together. The seed, starts, loss, optimizer and checks follow F272.
Every initial packet and score matched. At 5k and 10k the validation
16-ID donor leads were 6.65 and 11.26 points, above the stop floor.
F272 stopped at 10k, so compare learning only up to that point.

| Step | Protected 8 / 16 / 32 / 64, % | Shared F272, % |
|---|---|---|
| 0 | 93.80 / 1.82 / 1.26 / 1.21 | same |
| 500 | 93.80 / 2.70 / 2.29 / 2.15 | 35.58 / 7.10 / 6.89 / 6.88 |
| 2k | 93.80 / 4.03 / 2.79 / 2.67 | 14.31 / 9.42 / 8.02 / 7.19 |
| 5k | 93.80 / 8.64 / 5.30 / 3.87 | 20.89 / 16.25 / 13.11 / 9.23 |
| 10k | 93.80 / 13.10 / 8.00 / 6.08 | 29.02 / 22.55 / 16.92 / 11.79 |
| 20k | 93.80 / 15.78 / 10.09 / 7.09 | — |
| 30k | 93.80 / 16.71 / 10.85 / 7.56 | — |

## Terminal report blocks

Copy repeats the decoded text of one retained leaf. Default fills
other positions with the most frequent ID. Average over retained
positions. Both cost the same 12 bytes as the learned root.

| IDs | Correct | Donor | Copy | Default | Whole leaf | Exact span | Bits per ID |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 93.90% | 1.41% | 93.90% | 93.90% | 67.55% | 67.55% | 0.452 |
| 16 | 17.00% | 2.03% | 47.72% | 50.55% | 1.45% | 0 | 9.789 |
| 32 | 11.39% | 2.25% | 24.78% | 28.88% | 1.28% | 0 | 10.464 |
| 64 | 8.00% | 2.27% | 13.28% | 18.04% | 0.96% | 0 | 10.873 |

| Read path | Correct symbols | Exact packet | Mean cosine | Field mode | Copy one child twice |
|---|---:|---:|---:|---:|---:|
| 16 → 8 | 2.552% | 0 | 0.197 | 0.497% | 50.072% |
| 32 → 8 | 1.996% | 0 | 0.164 | 0.497% | 50.072% |
| 32 → 16 | 17.628% | 0 | 0.369 | 1.892% | 50.275% |
| 64 → 8 | 1.507% | 0 | 0.147 | 0.497% | 50.072% |
| 64 → 16 | 6.424% | 0 | 0.231 | 1.892% | 50.275% |
| 64 → 32 | 19.690% | 0 | 0.399 | 2.039% | 50.259% |

Distinct packets at 8, 16, 32 and 64 were 15,830, 8,103, 4,090
and 2,048. No packet exceeded 0.40%. Effective field vocabularies
(perplexity ranges) were 2,399–2,774, 330–536, 304–501 and 409–532.
The parent learned a much narrower vocabulary. Preserving the leaf
alone failed to teach the parent how to regenerate it. The same 96
bits carry eight times as much input at the top, so this leaves open
the effect of allowing more root capacity or changing the objective.

## Reproduce

Use [Makefile](Makefile), its archived inputs, PyTorch 2.10.0+cu128
and NumPy 2.4.2. The partly shared 3090 took 1,334 seconds for 30k
updates. The closed exam stayed sealed.

```sh
export OUT=$(mktemp -d) CUDA_VISIBLE_DEVICES=0
make test preflight
```

Check the [controls](../tasks/00262-subword-protected.json).

```sh
make run verify
cmp "$OUT/scores.json" "$OUT/verified.json"
```

The shared suites, frozen leaf and gradient checks, deterministic
packed-message replay and independent CPU recount passed.
