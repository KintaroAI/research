# F374 · What does each byte budget preserve for a frozen reader?

**Complete · Primary failed, four-bit 64-ID messages preserved performance**
· [Plan](../tasks/00362-subword-usefulbits.md)
· [Study](../dev/subword_usefulbits.py)
· [Tests](../dev/test_subword_usefulbits.py)
· [Audit](../dev/audit374.py)
· Source `57a92f5e` · `exp/00374`
· [Results](/home/user/data/research/llm-fundamentals/exp_00374/001_usefulbits/verified.json)

**Opening the 824-byte Hybrid recovered 250 of 512 name changes,
against 374 with full text and 372 with an exact suffix at 823
bytes.** Shorter messages beat deeper ones at both matched prices.
Only the 2,104-byte Random Four preserved both name and story results
within the planned margins. It needed over twice the packed text
size. Lossless Huffman stored the complete 544 IDs in **579.72 bytes**
on average.

## Same task, budgeted storage

Use the [F293](../00293-subword-prefix/README.md) histories. Each
edited pair differs in one name at one earlier position. A win
requires the frozen [F258](../00258-subword-dense/README.md) reader
to prefer each version's name in its own history. Separately measure
prediction on 2,048 natural histories with 32 subsequent subwords.
At each step provide only preceding true targets. The reader never
trains during measurement.

For each learned model, write the first 512 IDs, discard all input
and children, then open every root in order. Append the last 32
IDs exactly, costing 56 bytes. This measures content recovery without
search or address selection. Every learned model uses the full 544
reader positions.

* [F367](../00367-subword-shortbits/README.md) Hybrid and Two use
  eight messages of 64 IDs.
* [F357](../00357-subword-bitdepth/README.md) Three and Four use
  four messages of 128 IDs. Same continuation data and starting
  checkpoint as F367.
* [F346](../00346-subword-fourbits/README.md) Random Four uses
  eight messages of 64 at four bits per component.
* Earlier is F293 Hybrid Open with [F280](../00280-subword-trits/README.md)
  roots. Eight is [F323](../00323-subword-deploy/README.md)'s
  all-open FP16 reader. Both are verified archived outcomes.

## What the reader could use

Retained counts paired wins also won with Full. Cue counts cases
where both edited name IDs are correct in the context. Both requires
the cue and a paired win. Bits and first-target bits are costs per
subword, lower is better. Top is accuracy on 65,536 story targets.

| History | Bytes | Wins / 512 | Retained / 374 | Cue | Both | Bits | First | Top |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Full | 952 | 374 | 374 | 512 | 374 | 1.95654 | 1.9554 | 65.36% |
| Packed last 470 | 823 | 372 | 371 | 512 | 372 | 1.95616 | 1.9547 | 65.31% |
| Tail | 56 | 0 | 0 | 0 | 0 | 2.16957 | 2.2972 | 62.58% |
| Earlier | 824 | 210 | 199 | 316 | 192 | 2.01845 | 2.0582 | 64.53% |
| Hybrid | 824 | 250 | 236 | 300 | 206 | 2.03847 | 2.0671 | 64.31% |
| Three | 824 | 202 | 191 | 229 | 163 | 2.08938 | 2.1159 | 63.95% |
| Two | 1,080 | 301 | 290 | 388 | 279 | 1.99450 | 2.0001 | 64.91% |
| Four | 1,080 | 277 | 264 | 334 | 240 | 2.05163 | 2.0896 | 64.31% |
| Random Four | 2,104 | 374 | 371 | 507 | 372 | 1.95766 | 1.9560 | 65.31% |
| Eight | 8,248 | 372 | 371 | 504 | 368 | 1.95816 | 1.9603 | 65.33% |

The 470-ID suffix contains every edited name here. Its advantage
cannot tell us how much older information matters beyond this range.
Random Four lost three of Full's wins and gained three others.

## Paired differences

For each row subtract the second score from the first. Higher
name scores and lower bit costs are better. Resample 5,000 times
by complete pair or natural history, seed 2931. The primary
Hybrid test needed a lower bound above −5 points on names and an
upper bound below +0.01 bits against Full. Both requirements failed.

| Comparison | Name points [95%] | Story bits [95%] |
|---|---:|---:|
| Four − Full | −18.95 [−22.85, −15.04] | +0.09509 [+0.08766, +0.10308] |
| Hybrid − Earlier | +7.81 [+3.32, +12.30] | +0.02001 [+0.01401, +0.02608] |
| Hybrid − Full | −24.22 [−28.32, −19.92] | +0.08193 [+0.07551, +0.08869] |
| Hybrid − Packed | −23.83 [−27.93, −19.53] | +0.08231 [+0.07586, +0.08913] |
| Hybrid − Three | +9.38 [+4.49, +14.65] | −0.05091 [−0.05776, −0.04411] |
| Random Four − Full | +0.00 [−0.98, +0.98] | +0.00112 [+0.00057, +0.00172] |
| Three − Full | −33.59 [−38.09, −29.10] | +0.13284 [+0.12412, +0.14216] |
| Three − Packed | −33.20 [−37.70, −28.71] | +0.13322 [+0.12451, +0.14256] |
| Two − Four | +4.69 [+0.20, +9.18] | −0.05713 [−0.06415, −0.05049] |
| Two − Full | −14.26 [−17.77, −10.74] | +0.03796 [+0.03384, +0.04226] |

## What changed around a name

Text and names are the two copy rates over the 512 older IDs. Extra
counts pairs with decoded differences somewhere outside the one
edited position. All differences stayed inside its containing root.
The three group columns count paired wins.

| Model | Text | Names | Extra / 512 | Medium / 128 | Far / 128 | Transfer / 256 | Model bytes |
|---|---:|---:|---:|---:|---:|---:|---:|
| Full | — | — | — | 118 | 93 | 163 | 0 |
| Packed | — | — | — | 117 | 93 | 162 | 0 |
| Tail | — | — | — | 0 | 0 | 0 | 0 |
| Earlier | 85.61% | 84.30% | 504 | 83 | 49 | 78 | 27,087,205 |
| Hybrid | 81.59% | 80.41% | 506 | 89 | 61 | 100 | 27,087,205 |
| Three | 75.90% | 74.52% | 512 | 68 | 48 | 86 | 27,088,177 |
| Two | 90.58% | 89.70% | 488 | 102 | 74 | 125 | 27,087,049 |
| Four | 84.44% | 83.41% | 512 | 96 | 70 | 111 | 27,088,125 |
| Random Four | 99.67% | 99.63% | 101 | 118 | 92 | 164 | 27,090,357 |
| Eight | 99.77% | 99.75% | 30 | 118 | 92 | 162 | 27,089,625 |

**Hybrid won 40 more pairs than Earlier despite preserving 16 fewer
cue pairs.** It also copied less text and cost more bits. In 44
Hybrid wins at least one cue differed from the intended ID. The
reader might still recognize a partially recovered name or use
changes elsewhere. A controlled exchange of only the two decoded
cue positions could distinguish those possibilities. Different
pretraining and practice histories limit attribution.

Model bytes count one writer and its decoder. The F258 reader
and tokenizer are shared. The actual lossless Huffman file took
1,780,886 bytes over 3,072 histories, including a 10,000-byte
codebook and two-byte record lengths. That works out to 579.72
bytes per 544 IDs compared with 291.04 per 256 on F357's separate
panel. The test measures storage and frozen-reader predictions on
open examples. It gives no evidence for a faster reader, retrieval
across many roots or unrestricted generation.

## Qualification and reproduction

Reproduced the Full, Packed and Tail choices and losses from F293.
The five current writers each matched bytes and decoded IDs on all
103 common first halves across the F293 and F357 panels. Edits stayed
within the containing message. Donor rotations matched. Giving both
versions the same unrelated older content yielded zero paired wins.
Changing subsequent teacher-forced targets left the first prediction
unchanged. Fixed-width and Huffman records round-tripped exactly.

Five study tests and both repository suites passed. Fresh-process
replay reproduced every serialized record, reconstructed ID and
prediction. Independent CPU checks reproduced histories, costs,
paired bounds and decisions. No closed exam was opened.

Use the [Makefile](Makefile) with F257, F258, F263, F280, F284,
F289, F293, F314, F323, F346, F357 and F367 on the 4090.

```sh
export OUT=$(mktemp -d) CUDA_VISIBLE_DEVICES=1
make test preflight
# Inspect setup.json against the registered gates.
make run verify
cmp "$OUT/scores.json" "$OUT/verified.json"
```
