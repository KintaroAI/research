# F160 · Does compressed history need to match the story?

**Inconclusive · 29 December 2026** · [Plan](../tasks/00148-summary-content.md) · [Setup](/home/user/data/research/llm-fundamentals/exp_00160/001_content/setup.json) · [Verified results](/home/user/data/research/llm-fundamentals/exp_00160/001_content/verified.json)

**Real but unrelated summaries recovered most of the loss caused
by removing the original ones.** At 8,192 bytes, the penalty for
using the wrong story was 0.002514 and 0.000031 bits per byte.
Both were positive, both below the planned 0.005 threshold.
Using zeros gave much larger penalties of 0.010359 and 0.000352.

The first 8k start motivated this test. On that reader, switching
from zeros to an unrelated story recovered 76% of the loss. On
the other start it recovered 91% of a much smaller loss. Neither
the material matching rule nor the interchangeable-summary rule
passed on both starts. This explains why erasure alone can make
the role of memory look larger than the evidence supports.

## Changing only the earlier summaries

Freeze both Cross starts from [F156](../00156-story-normalized/README.md)
and [F157](../00157-story-normalized-long/README.md). Use one 3090,
normalized BF16 queries and keys, Flash attention and FP32 readout for
every condition. Each row scores the same 8,388,608 held targets.
Columns show loss in bits per byte and top-one accuracy.

* Intact (I) keeps the original pooled keys and values at all layers.
* Erased (E) fills the old slots with zeros. Those slots still compete
  for attention.
* Donor (D) replaces every earlier summary with a summary made by the
  same model at the same position and scale in a disjoint passage.
  The query and local bytes still come from the scored text. The
  changed attention can affect later hidden states.

| Length / start | Intact | Erased | Donor |
|---|---:|---:|---:|
| 2k / 1461 | 0.778499 / 82.8003% | 0.778607 / 82.7987% | 0.778521 / 82.8000% |
| 2k / 1462 | 0.787026 / 82.6436% | 0.787137 / 82.6410% | 0.787043 / 82.6418% |
| 8k / 1461 | 0.849474 / 81.3066% | 0.859832 / 81.0809% | 0.851988 / 81.2505% |
| 8k / 1462 | 0.805845 / 82.2102% | 0.806197 / 82.2047% | 0.805876 / 82.2101% |

## Paired changes in loss

Positive D − I means the correct summaries helped prediction. The
0.005 practical threshold applies to that contrast on both long
starts. Both confidence intervals must also exclude zero in the
positive direction. To favor interchangeable nonempty summaries
we required E − I of at least 0.005 and both D − I intervals
inside ±0.001 on each long start.

| Length / start | Change | Bits/byte | By recipient | By donor |
|---|---:|---:|---:|---:|
| 2k / 1461 | D − I | +0.000022 | [+0.000007, +0.000036] | [+0.000007, +0.000036] |
| 2k / 1461 | E − I | +0.000107 | [+0.000083, +0.000130] | [+0.000085, +0.000128] |
| 2k / 1461 | D − E | -0.000085 | [-0.000105, -0.000066] | [-0.000108, -0.000062] |
| 2k / 1462 | D − I | +0.000017 | [+0.000002, +0.000032] | [+0.000003, +0.000033] |
| 2k / 1462 | E − I | +0.000111 | [+0.000088, +0.000134] | [+0.000086, +0.000135] |
| 2k / 1462 | D − E | -0.000093 | [-0.000118, -0.000069] | [-0.000115, -0.000072] |
| 8k / 1461 | D − I | +0.002514 | [+0.002394, +0.002632] | [+0.002403, +0.002628] |
| 8k / 1461 | E − I | +0.010359 | [+0.010215, +0.010503] | [+0.010206, +0.010502] |
| 8k / 1461 | D − E | -0.007844 | [-0.008029, -0.007665] | [-0.008006, -0.007667] |
| 8k / 1462 | D − I | +0.000031 | [+0.000012, +0.000048] | [+0.000011, +0.000050] |
| 8k / 1462 | E − I | +0.000352 | [+0.000326, +0.000378] | [+0.000323, +0.000381] |
| 8k / 1462 | D − E | -0.000321 | [-0.000349, -0.000294] | [-0.000350, -0.000293] |

For the length comparison pair all recipient and donor bytes.
Each length had its own training trajectory and row boundaries.
A larger change does not identify a longer dependency.

| Start | 8k − 2k | By recipient | By donor |
|---|---:|---:|---:|
| 1461 | +0.002492 | [+0.002372, +0.002612] | [+0.002382, +0.002606] |
| 1462 | +0.000014 | [-0.000013, +0.000038] | [-0.000012, +0.000040] |

Each interval uses 2,000 paired resamples. Resample the scored text
in 128 groups of 65,536 bytes (seed 146). For the second interval
resample 64 donor chunks (seed 160), keeping all 16 uses together.
The validation bank supplied those chunks in one random order repeated
16 times. At 2k we divided each 8k chunk into four aligned sequences.
Neither interval measures variation between trained models.

## Where the change appears

D − I in bits/byte. The first two columns split every 128-byte
block by query offset. The others group positions from the start
of the sequence. Before position 256 there is no older block.

| Length / start | First 16 | Other 112 | 0–255 | 256–511 | 512–1023 | 1024–2047 | 2048–4095 | 4096–8191 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 2k / 1461 | +0.000026 | +0.000021 | +0.000000 | +0.000011 | +0.000045 | +0.000018 | — | — |
| 2k / 1462 | +0.000007 | +0.000019 | +0.000000 | +0.000010 | +0.000019 | +0.000023 | — | — |
| 8k / 1461 | +0.002925 | +0.002456 | +0.000000 | +0.000586 | +0.002240 | +0.002952 | +0.002592 | +0.002678 |
| 8k / 1462 | +0.000050 | +0.000028 | +0.000000 | -0.000029 | +0.000034 | +0.000042 | +0.000051 | +0.000023 |

The first 8k reader showed a cost beyond the first few blocks.
The second reader was better overall yet had almost no penalty
even late in the row. Donors preserve the natural range of keys
and values in distribution but can change attention mass and
introduce incompatible information. These observations cannot
show that Cross recalled a specific fact. Use the
[paired-name test](../00158-normalized-name/README.md) to
check a change to one discrete fact.

## Verification

Preflight and measurement took 68.05 seconds. All four frozen
readers passed the direct FP64 donor check. Identity replacements
reproduced intact logits exactly, as did zero replacements against
erasure. Future edits preserved the required prefixes. The independent
scorer checked donor indices and all saved 128-byte blocks.
Intact loss, erased loss and their difference reproduced the original
audits within 1.42 × 10⁻⁸ bits per byte including the FP64 correction
for F157. The first 256 positions were identical for all conditions.

This test used the open data only. The closed exam stayed sealed.
For reproduction use the same F146 cache with verified F156 and
F157 artifacts, the topic environment and a fresh output.

```sh
export OUT=/tmp/rebuild-f160/001_content CUDA_VISIBLE_DEVICES=0
make -C ../dev test_all
make test preflight
make run verify
make -C ../dev test_all
```

[Intervention](../dev/summary_intervention.py) · [Measurements](../dev/summary_content.py) · [Independent checks](../dev/check_summary_content.py)
