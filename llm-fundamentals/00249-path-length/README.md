# F249 · Can a trained reader keep retrieving names at 16K and 32K?

**Inconclusive beyond 8K** · [Plan](../tasks/00237-path-length.md)
· [Driver](../dev/path_length.py) · [Tests](../dev/test_path_length.py)
· [Recount](../dev/audit249.py) · Source `3a4bdf3c` · `exp/00249`
· [Verified scores](/home/user/data/research/llm-fundamentals/exp_00249/001_length/verified.json)

**Dense itself lost almost every paired name at 16K and 32K.**
Its two starts fell from 84 and 104 wins out of 128 at 8K to
zero and one at both longer lengths. On the same ordinary text
its average cost rose from about 0.77 to 4.87–5.36 bits per byte.
Neither longer length qualified for a search comparison. Key4
passed all three requirements at 8K.

## What changes as prompts grow?

Keep the same 128 [F242](../00242-path-transfer/README.md)
name questions at all lengths. Select eight of the sixteen
stories on each query page with NumPy seed 249. Each story has
two alternative first mentions and two candidate completions.
Keep 800–1,279 intervening bytes fixed and prepend 8K or 24K
real bytes from open report windows 512–919. The shorter
extension is the suffix of the longer one. All four variants
get the same extension. The first answer query moves from
positions 4,097–8,012 to 12,289–16,204 and 28,673–32,588.

For ordinary text keep [F245](../00245-path-combined/README.md)'s
32 report windows 456–487. Supply the actual preceding text
in each longer prompt. Score the same 262,144 next-byte targets
at each length, including the trailing byte. No score from the
extra prefix contributes to bits per byte (BPB).

Use both trained starts from F245, frozen after 5,000 matched
updates. Dense uses [F231](../00231-fold-tune/README.md)'s
weights. Recent and Key4 share the [F238](../00238-recent-tune/README.md)
weights. Run [F244](../00244-path-precision/README.md)'s
BF16 kernels on one RTX 4090, including FlashAttention for
Dense. Each reader computes every position. In the final layer
Key4 opens the four most similar pooled keys per eligible head
and query, descends toward the stronger child and keeps each
sibling, replacing the original group's contribution.
The model receives no hints about answer positions.

## Eligibility and quality

Sum causal log probabilities for all bytes of each spelling.
A pair wins only if both preferences strictly follow the earlier
name. Influence is half the swing in spelling log odds, in bits.
A length qualifies only if Dense wins at least 64 pairs with
positive median influence on **each** start. Where eligible,
require all three [F245 criteria](../tasks/00233-path-combined.md)
on both starts. Key4 must win at least 80% as many pairs as
Dense with positive median influence, gain at least five
percentage points over Recent with a positive lower 95% bound,
and cost at most 0.005 extra BPB over Dense.

The pooled column counts the matched subset of 114 names
whose earlier mention remained compressed at every length.
Name bits average the matching spelling under both versions.
Gains and losses compare each reader against itself at 8K.

| Start | Length | Reader | Wins /128 | Pooled /114 | Influence | Name bits | BPB | Won / lost vs 8K |
|---|---|---|---|---|---|---|---|---|
| 1461 | 8K | Dense | 84 | 75 | 6.67 | 6.22 | 0.770774 | — |
| 1461 | 8K | Recent | 31 | 29 | 2.46 | 9.16 | 0.766122 | — |
| 1461 | 8K | Key4 | 93 | 80 | 7.44 | 5.93 | 0.766401 | — |
| 1462 | 8K | Dense | 104 | 92 | 7.35 | 5.34 | 0.763790 | — |
| 1462 | 8K | Recent | 45 | 39 | 2.70 | 8.46 | 0.759668 | — |
| 1462 | 8K | Key4 | 112 | 99 | 7.67 | 5.20 | 0.760072 | — |
| 1461 | 16K | Dense | 0 | 0 | 0.0202 | 22.88 | 5.236332 | 0 / 84 |
| 1462 | 16K | Dense | 1 | 1 | 0.0201 | 22.27 | 5.361619 | 0 / 103 |
| 1461 | 32K | Dense | 0 | 0 | −0.0017 | 22.12 | 5.358414 | 0 / 84 |
| 1462 | 32K | Dense | 1 | 1 | 0.0025 | 20.21 | 4.868259 | 0 / 103 |

The native Dense problem spans every text window. The lowest BPB
of any longer window was 4.23. The highest at 8K was 0.92.
Both longer lengths failed the Dense requirement before any
Recent or Key4 report measurement. No conclusion about their
relative quality at those lengths follows from this test.

## Key4 at 8K

Each row gives paired wins gained and lost by Key4 against each
control. The win change is in percentage points against Recent.
The BPB change is against Dense. Brackets show 95% percentile
intervals from 5,000 paired bootstrap samples of stories and
windows with NumPy seed 249.

| Start | vs Recent | Win change [95%] | vs Dense | BPB change [95%] |
|---|---|---|---|---|
| 1461 | 62 / 0 | +48.44 [+39.84, +57.03] | 14 / 5 | −0.00437 [−0.00489, −0.00385] |
| 1462 | 67 / 0 | +52.34 [+43.75, +60.94] | 11 / 3 | −0.00372 [−0.00435, −0.00316] |

Every Recent win survived opening four paths. The average
ordinary loss increased by 0.00028 and 0.00040 BPB against
Recent. Both remained below matched Dense. Intervals for
the longer text contrasts in the raw results are descriptive
because their preceding context overlaps.

## The changed context

The extension itself contains at least one candidate name as a
case-insensitive word on 92 of 128 stories at 16K and 116 at
32K. Both names occur in 25 and 62 extensions. These are
competing cues shared by both versions of each question.

The same name gap can also land in a different group. Recent
allocates more slots when another power of two is crossed.
At 8K the first letter is initially in a group of two keys
in 85 stories and four in 43. At each longer length that
distribution becomes 14 exact, 79 in pairs and 35 in fours.
The 114-story diagnostic keeps earlier names pooled at
every layer-four answer query at all three lengths.

Within that subset at 8K, Key4 gained 51 and 60 pairs against
Recent, with no losses. Extending the prompts eliminated
essentially all Dense recall in that subset too.

## Checks and limits

All 408 shifted story and pilot inputs and 96 text windows
passed the alignment checks. Earlier predictions were unchanged
under all 18 future edits. Outputs changed by at least 16.75
on the edited side. Suppressing path opening changed the final
attention outputs by at least 0.356. Across 72 pilot layer
checks including late positions, BF16 attention differed by at
most 0.182% relative RMS from direct FP64 on the same rounded
states. The 8K Dense loss changed by at most 0.000323 BPB
from F245's FP32 reference.

Reloading all measured checkpoints and independently reducing
the logits reproduced 5,120 full-spelling scores within 1e−6
bits and 320 window scores within 1e−8 BPB. A separate CPU
recount agreed on the thresholds and paired intervals.

The [reader](../dev/crossed.py) adds absolute sinusoidal codes.
The extra bytes push the entire ordinary scoring region beyond
the trained position range. A useful control is to offset the
codes on the original 8K prompts without prepending any bytes.
That would test whether position alone can cause this failure.

Adding history changes the absolute positions, keys and
competition. This measures tolerance of extra history at
fixed recall distance. It does not establish retrieval across
a 32K gap, generation quality, or throughput. The open prompts
and training method are familiar. The closed exam stayed sealed.

## Reproduce

Use the topic Python environment. Provide the archived runs
named in the [Makefile](Makefile), set `CACHE` to the absolute
F146 stream directory and use GPU 1. From this folder run the
checks into a fresh directory.

```sh
export OUT=$(mktemp -d) CUDA_VISIBLE_DEVICES=1
make test preflight
```

After setup passes and admission is confirmed, run both commands
within twelve GPU minutes including preflight.

```sh
make run verify
```
