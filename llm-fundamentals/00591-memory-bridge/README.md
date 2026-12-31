# F591 · Both answer objectives lost the assignments

**Negative.** [Plan](../tasks/00579-memory-bridge.md) · [Setup](../tasks/00579-memory-bridge.json)
· [Endpoint controls](../tasks/00579-memory-bridge-controls.md)
· [F314 interface](../dev/memory_eight.py) · [Training](../dev/memory_bridge.py)
· [One-hop controls](../dev/memory_endpoint.py) · [Independent recount](../dev/memory_bridge_audit.py)
· [Joint results](/home/user/data/research/llm-fundamentals/exp_00591/001_bridge/joint/results.json)
· [Single results](/home/user/data/research/llm-fundamentals/exp_00591/001_bridge/single/results.json)
· Fit `add42798`, scoring `76121248` · Tag `exp/00591`

**Both adapters solved 0/128 complete scenes after 1,024 updates.**
The old decoder independently recovered all 492 test records exactly.
Both objectives failed on individual records too. We have no evidence
that these soft prefixes communicate the relation to the reader.

## Did the name follow both changes?

[F590](../00590-memory-reader/README.md) qualified inverse English. Keep
that exact test. Single alternated object-to-color and color-to-owner
questions on individual records. Joint trained on the composite
object-to-owner question. Report strictly better first-token logits
for the right answer than the other actor. Ties fail.

| Input | Pair / 1,024 | Unrestricted / 1,024 | Four / 256 | Eight / 128 | Opposite order / 62 | Positions |
|---|---:|---:|---:|---:|---:|---:|
| English | 961 | 962 | 201 | 88 | 26 | 51 |
| Compact text | 945 | 945 | 197 | 87 | 26 | 37 |
| Joint | 504 | 316 | 0 | 0 | 0 | 31 |
| Single | 503 | 45 | 0 | 0 | 0 | 31 |

Fixing one assignment throughout each scene also solved zero groups.
Unlike F590's erasure this holds the words constant and eliminates
the information about the swap. Swapping each input instead permutes
the eight rows. These are checks on the same sample. Both fitted
models missed 70% rows, 44 complete scenes and 13 opposite-order
scenes. The Wilson 95% upper endpoint at zero was 2.9%. See
[per-arm checks](/home/user/data/research/llm-fundamentals/exp_00591/001_bridge/audit.log).

| Component question | English | Joint | Single |
|---|---:|---:|---:|
| Which color contains this item? | 980 | 512 | 504 |
| Who has the colored box? | 1,024 | 510 | 502 |

Counts are per 1,024 occurrences with 496 unique object questions
and 488 distinct owner questions. With Single the unrestricted
readout got 436 color and 408 owner answers. Learning to output
plausible names and colors can lower loss while the answers remain
insensitive to the requested assignment.

## Input audit and cost

Use [Eight](../00314-subword-dose/README.md) with F257 subwords.
Padding 16-token records with periods had recovered only 10/62
direct and 47/62 inverse pilot owner records. A fixed prefix of
“ It was fun.” in the spare positions restored 62/62 in each of the
four wording and role cells. Keep natural fill throughout. The
original decoder is used only to check the messages. Both pilot
GPUs matched Qwen's ordinary input path exactly, scored 237/256
English questions, and passed frozen parameter, independent record,
metric and gradient tests. Whole pilot counts differed by one across
GPUs, so evaluate both endpoints on the 4090.

The two FP16 vectors cost 1,024 bytes per record, cached in FP32
while training. Only the shared 4,467,200-parameter MLP learns.
Each isolated record becomes four continuous vectors and a newline.
No history cache, original text, answer options or questions enter
the MLP. F590's question follows in the same context. The fixed
reader scores the first token against the full vocabulary during
training. No role labels enter the joint fit.

AdamW, seed 591, 4,096 training scenes, batch 32 and the same sampled
rows in each arm. Each stopped by plan with trained and joint pilot
scores below 55% at steps 512 and 1,024. Joint took 144.6 s on the
4090 (peak 9.78 GB allocated), Single 296.7 s on the 3090 (9.46 GB).
The learned reader took 2.16 s per 1,024 rows after loading and
encoding at batch 64. Scores and logits are replayed from terminal
weights. This single-seed test does not rule out another objective,
a stronger representation or longer training.

## Reproduction

Use the [F590 environment](../00590-memory-reader/README.md#reproduction)
and fetch its pinned Qwen files first. The two archived inputs are
verified by [hash](../dev/memory_eight.py). Use a fresh OUT directory.

```sh
export OUT=$(mktemp -d)
make writer
make pilot ARM=joint
make pilot ARM=single
make combine
make train ARM=joint
make train ARM=single
make score verify ARM=joint
make score verify ARM=single
make audit
```

The CPU check rereads the English independently, including all
swapped records, one-hop questions and reported answer counts.
