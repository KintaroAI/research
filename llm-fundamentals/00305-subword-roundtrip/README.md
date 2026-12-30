# F305 · When an incorrect memory stops changing

**Complete · Mean passed, compact readers accumulated errors**
· [Plan](../tasks/00293-subword-roundtrip.md)
· [Rewrite](../dev/subword_roundtrip.py) · [Scoring](../dev/roundtrip_score.py)
· [Audit](../dev/audit305.py) · [Tests](../dev/test_subword_roundtrip.py)
· Source `48a52f2a` · `exp/00305`
· [Results](/home/user/data/research/llm-fundamentals/exp_00305/001_roundtrip/verified.json)

**All 2,048 passages stopped changing under Mean. Only 1,023
were correct.** A reader can be very stable while preserving
a mistake indefinitely.

## Read, rewrite and repeat

For each of 2,048 open [F263](../00263-subword-recursion/README.md)
passages of 64 subwords, write the IDs into one root, erase the
input and descend from that root. Feed the 64 greedy output IDs
back to the writer. Repeat to 16 passes with frozen weights.
No tokenization round trips or resets. Test five readers on the
same passages. A lossless 14-bit text copy takes 112 bytes.

| Reader | Bytes | 1 | 2 | 4 | 8 | 16 | Additional damage |
|---|---:|---:|---:|---:|---:|---:|---:|
| Mean | 1,024 | 98.28% | 98.05% | 98.01% | 98.00% | 98.00% | 0.27% |
| [Preserve](../00289-subword-preserve/README.md) | 1,024 | 97.23% | 96.85% | 96.76% | 96.76% | 96.76% | 0.47% |
| [Uniform](../00296-subword-prevention/README.md) | 1,024 | 98.63% | 98.49% | 98.47% | 98.46% | 98.46% | 0.17% |
| [Hybrid](../00280-subword-trits/README.md) | 96 | 85.45% | 80.42% | 76.11% | 73.96% | 73.65% | 12.17% |
| [Edges](../00298-subword-edges/README.md) | 96 | 60.20% | 49.35% | 39.02% | 30.00% | 22.28% | 44.06% |

The five middle columns measure token accuracy against the
original. Additional damage counts any position correct on
pass one and wrong at least once later, even if repaired.
The denominator is all 131,072 positions. Mean's damage was
0.27% [0.24, 0.31], below the one-point limit. It retained over
95% of the tokens and a donor gave 1.39%. Uniform ended 0.46
points [0.38, 0.54] above Mean with 0.10 points less additional
damage. Intervals use 5,000 paired resamples of whole passages.
These checkpoints have different training histories.

## Fixed points and cycles

Once two successive outputs are identical, this deterministic
mapping must keep repeating them. Repeated bytes and readouts
were checked whenever inputs coincided.

| Reader | Correct fixed | Wrong fixed | Longer cycle | Unresolved by 16 |
|---|---:|---:|---:|---:|
| Mean | 1,023 | 1,025 | 0 | 0 |
| Preserve | 681 | 1,367 | 0 | 0 |
| Uniform | 1,169 | 879 | 0 | 0 |
| Hybrid | 6 | 2,031 | 4 | 7 |
| Edges | 0 | 5 | 0 | 2,043 |

All four Hybrid cycles had period two. Its 2,031 wrong fixed
points include many different stories. Edges was still changing
on nearly every row. Sixteen passes cannot determine its limit.

## Do the same people still give the same object?

Open 384 pairs of passages from [F285](../00285-subword-handoff/README.md)
that reverse giver and recipient. Count all 768 passages. Also
check both members of each pair. A success requires the complete
argument triple and legal transfer syntax at the original offset.

| Reader | Triples at 1 | Triples at 16 | Pairs at 1 | Pairs at 16 |
|---|---:|---:|---:|---:|
| Mean | 113 | 102 | 40 | 38 |
| Preserve | 150 | 124 | 55 | 41 |
| Uniform | 267 | 251 | 105 | 98 |
| Hybrid | 2 | 0 | 0 | 0 |
| Edges | 0 | 0 | 0 | 0 |

Uniform preserved 251/267 initially correct triples at every
pass. It already failed on 501/768 at the first pass. These
scripted cases test literal event preservation. They cannot
show whether paraphrases keep their meaning.

## Reproduce

Use [the listed inputs](Makefile) including F298. Eight tests,
initial packet and choice reproduction, byte replay, independent
CPU transition and cycle checks and both shared suites passed.
The closed exam stayed sealed.

```sh
export OUT=$(mktemp -d) CUDA_VISIBLE_DEVICES=1
make test preflight
```

Check [requirements](../tasks/00293-subword-roundtrip.json), then run

```sh
make run verify
cmp "$OUT/scores.json" "$OUT/verified.json"
```
