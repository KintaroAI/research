# F644 · The right reader input can have a very close neighbor

**Stopped before the ownership questions.** We recovered all 337
original input vectors. Qwen gave identical scores for the next token
in every case. Two inputs had another candidate closer than the
[predeclared margin](../tasks/00632-e5-canonical.md) allowed.
This check isolates the representation. We still do not know how well
the protected projection in [F638](../00638-e5-lexical/README.md)
works without the list of 81 familiar tokens.

## Three meanings of a match

| Probe set | Same token ID | Same input bytes | Same full score vector | Clear winner |
|---|---:|---:|---:|---:|
| Training words | 81/81 | 81/81 | 81/81 | 81/81 |
| Other ordinary tokens | 252/256 | 256/256 | 256/256 | 254/256 |

[F641](../00641-e5-vocab/README.md) found 1,926 Qwen IDs belonging to
56 shared input embeddings. We kept every ordinary ID in scope and
searched 149,773 distinct BF16 input rows. Each representative is the
lowest of the IDs sharing all 2,048 coordinates byte for byte. No
threshold groups slightly different vectors. The independent CPU check
rebuilt the entire partition from the original weight shard.

The same 81 known tokens and seed-641 sample of 256 other tokens were
each their own query. The nearest class by float64 cosine supplied the
last vector following the chat start. We compared full next-token scores
to a direct ID read in the frozen Qwen2.5-3B-Instruct reader. Rotating the
chosen vectors by one within each set changed all 337 score vectors.
The admission audit checks the saved score hashes and the raw inputs.
It does not run the language model a second time.

## Why the comparison stopped

| Original ID | Returned representative | IDs sharing its vector | Gap exceeds 1e−12 |
|---:|---:|---:|---|
| 138110 | 83971 | 92 | yes |
| 140750 | 178 | 144 | yes |
| 127158 | 123876 | 188 | no |
| 141942 | 177 | 600 | no |

The last two representatives are each other's runner-up. They differ
in one coordinate by 4.7684 × 10⁻⁷. An audit using exact integer dot
products and an 80-digit decimal calculation found the same positive
gap in both directions, **6.9361 × 10⁻¹³**. This is a real near tie
between two distinct rows. In the known pool the smallest gap was 0.0843.

The numerical floor was a decision to require separation. It says
nothing about the importance of these inputs in actual memory. The
observed winner was correct in both cases. A future test could explicitly
certify close winners and keep true ties unresolved. Store original
IDs when verbatim text matters.

The lab blocked the remaining qualification, including text and replay
controls. No downstream projection, ownership questions, or paired
reader comparisons were run. Only preflight is audited. One pinned
reader, open probes, one RTX 3090. Closed exam sealed.

## Reproduce

Use the [F641 archive](../00641-e5-vocab/README.md) and the same
Qwen revision aa8e72537993ba99e69dfaafa59ed015b17504d1. See the
[search](../dev/e5_memory/canonical.py), [gate](../dev/e5_memory/canonical_gate.py)
and [audit](../dev/e5_memory/canonical_audit.py). Artifacts are under
`~/data/research/llm-fundamentals/exp_00644/001_canonical/`.

```sh
cd llm-fundamentals/00644-e5-canonical
out=$(mktemp -d)
make setup check OUT="$out"
# Expected stop at self/unseen. Inspect qualification.json.
make audit OUT="$out"
```
