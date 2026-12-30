# F335 · Can the tree correct errors as they accumulate?

**Complete · Negative** · [Plan](../tasks/00323-subword-multistep.md)
· [Study](../dev/subword_multistep.py) · [Tests](../dev/test_subword_multistep.py)
· [Audit](../dev/audit335.py) · Source `d11b7ddd` · `exp/00335`
· [Results](/home/user/data/research/llm-fundamentals/exp_00335/001_multistep/verified.json)

**The generated leaves looked much closer to their targets, but
the recovered text got slightly worse.** At 256 subwords, cosine
similarity to the original leaf rose from 0.445 to 0.937.
Similarity to its wrong sibling also rose, from 0.245 to 0.762.
Correct subwords fell from 68.97% to 68.52%.

## What changed

Repeat [F324 Plain](../00324-subword-deepcopy/README.md), the stronger
of its two 256-ID readers. Both fits started from the same
[F314 Eight](../00314-subword-dose/README.md) weights with two copied
depth rows. The same four-layer Transformer writes and opens every
level. Both use 60,000 updates on identical batches of eight natural
passages, fresh AdamW, the same rates, clipping, sampled text losses
and FP16 transmissions. One root stores two 256-wide vectors for
1,024 bytes. Packed source text costs 448 bytes.

Plain learned to match original child packets one step below each
saved level. From the root, a guess at 128 is itself expanded to
guess two 64s. Multi also checks those guesses against the original
64s, and similarly for every longer descent. Targets are detached.
Plain weights the five immediate edges by 0.1 each. Multi assigns
0.05 to each immediate edge and 0.025 to each of ten longer paths.
The original children are never supplied during free descent.

## Text recovery

Each row saves the indicated level and opens it from bytes on the same
512 clean passages. Exact means all IDs of one saved span. Whole means
all 256 IDs, combining multiple saved spans where applicable.

| IDs per message | Plain correct | Multi correct | Plain exact | Multi exact | Spans | Plain whole | Multi whole |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 99.03% | 99.02% | 15,257 | 15,250 | 16,384 | 117 | 114 |
| 16 | 99.02% | 99.01% | 7,143 | 7,135 | 8,192 | 118 | 113 |
| 32 | 98.98% | 98.97% | 3,170 | 3,165 | 4,096 | 112 | 110 |
| 64 | 98.50% | 98.52% | 1,060 | 1,075 | 2,048 | 57 | 68 |
| 128 | 91.84% | 91.70% | 2 | 3 | 1,024 | 0 | 0 |
| 256 | 68.97% | 68.52% | 0 | 0 | 512 | 0 | 0 |

Multi fixed 5,169 Plain errors at 256 while breaking 5,751 correct
positions. The paired difference was **−0.44 points** [−0.60, −0.29],
below the required two-point gain and positive lower bound. Multi also
missed [F279's](../00279-subword-depth/README.md) 90% criterion.
Decoder cost rose from 2.170 to 2.206 bits per subword. At 128, the
difference was −0.14 points [−0.24, −0.04]. Two 128s cost 2,048 bytes
and never produced an intact 256-ID passage.

Four 64s cost 4,096 bytes. Whole passages improved by 2.15 points
[0.39, 4.10]. The exact 64-ID span difference of 0.73 points
[−0.54, 2.00] was less conclusive. This is secondary, and
[F324 Random](../00324-subword-deepcopy/README.md) already got
351 whole passages with four 64s. [F343](../00343-subword-breadth/README.md)
tested alternatives at the original byte cost.

### Where the cosine gain came from

The following measurements all start with just the saved 256-ID
root. Each generated message is compared to the original at its
own position and to the other child of its parent.

| Compared with | 128 | 64 | 32 | 16 | 8 |
|---|---:|---:|---:|---:|---:|
| Plain correct | .956 | .867 | .600 | .363 | .445 |
| Multi correct | .950 | .940 | .941 | .938 | .937 |
| Plain sibling | .703 | .595 | .329 | .089 | .245 |
| Multi sibling | .663 | .670 | .715 | .707 | .762 |

Across all ten longer paths the average cosine rose from .730 to
.962. Across the direct edges it moved from .981 to .979. At eight
IDs, the mean advantage over the sibling fell from .201 to .175.
The correct leaf still beat its sibling in 99.88% of comparisons,
up from 99.63%. All 512 saved roots remained distinct. More of
the representation can be shared with the sibling while the order
remains detectable. These checks do not establish a complete
collapse or identify a cause for the lost detail.

### Controls

At 256, the top 100 training IDs fell from 84.38% to 84.06% correct.
The remaining IDs fell from 40.23% to 39.55%. On the first occurrence
of each of 3,930 distinct IDs Multi fixed 76, lost 111 and finished
with 536 correct against 571. Unrelated roots yielded 1.62% and
replacing either slot gave 34.97% or 35.14%. The required 30-point
donor gap held at all levels, and the 64-ID read stayed above 95%.
Multi beat retaining a single 128 and filling the other half with
the most common ID by 19.14 points [18.79, 19.47].

Intervals resample whole 256-ID passages 5,000 times. This is one
start on a reused open panel, selected adaptively by the previous
comparison. New data or starts could change small differences.

## Reproduce

Use the [Makefile](Makefile) with F257, F279, F314 and F324 on
the RTX 4090. Fitting took 1,417 seconds with overlapping jobs.
The closed exam remained sealed.

```sh
export OUT=$(mktemp -d) CUDA_VISIBLE_DEVICES=1
make test preflight
```

Check [requirements](../tasks/00323-subword-multistep.json).
The first CPU test required an identical vector to give exactly
zero cosine error. Float32 gave 1.19 × 10⁻⁷, so the test now
allows 2 × 10⁻⁷. F324 packets and predictions replayed exactly.
All fifteen training terms matched separate descents within
2.99 × 10⁻⁷, and the direct-only weights recovered the old loss.
Target detachment, prediction gradients, sibling changes and
optimizer checks passed.

```sh
make run verify
cmp "$OUT/scores.json" "$OUT/verified.json"
```

Six tests, the initial shared suite, endpoint replay, fresh packet
and choice replay and CPU recount passed. The two reductions of
bits per ID differed by at most 1.43 × 10⁻¹⁴.
