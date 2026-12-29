# F162 · A few exact keys recover names while ordinary text suffers

**Complete · 29 December 2026** · [Plan](../tasks/00150-name-landmarks.md) · [Inspect which bytes are visible](/home/user/data/research/llm-fundamentals/exp_00162/001_landmarks/comparison.html) · [Verified scores](/home/user/data/research/llm-fundamentals/exp_00162/001_landmarks/verified.json)

**At 256–511 intervening bytes, prioritizing capitals solved 106
and 112 of 128 name pairs. Random priority solved 1 and 9.** Full
attention solved 107 and 116. That meets the narrow retrieval test.
But applying the same restriction to ordinary text increased loss
by 0.41250 and 1.22492 bits per byte, far above the 0.05 warning
threshold. The configuration is unsuitable as a general replacement
for full inference.

## What changed

Take both frozen **Dense** readers from [F156](../00156-story-normalized/README.md).
These full-attention models already knew how to copy. Change only
the visible positions in all four layers. This experiment does
not teach a sparse model to perform the same operation.

* Full can read every causal key. Local sees only the previous
  128-byte block and the causal part of the current one.
* Random adds 16 exact key and value pairs per nonempty older
  range. The closest range spans one block, the next spans two,
  then four and so on, truncated at the start. Each position has
  a unique priority from one random permutation fixed across inputs.
* Capitals has the same budget. An ASCII capital and each of its
  next three bytes get priority over the other bytes, with ties
  broken by the same permutation. No dictionary, query position
  or identity of the answer enters the selector. Keys are shared
  across queries within a block. Their vectors vary by head and layer.

Compute the top 16 within each block first. Merge two lists at a
time, keeping only 16. A discarded position cannot outrank all 16
positions from its half in a larger range. Each scale does bounded
work per block. At fixed width, block size and budget this gives
O(T log T) selection and attention. Only the independent check
materializes a square mask.

## What the name result means

As in [F158](../00158-normalized-name/README.md), change the earlier
name in a held story, then score both candidate names at the next
mention. Credit requires choosing the correct name on **both** versions.
Each of the four groups has 128 pairs. We chose the primary 256–511
group after seeing the full reader miss the 640+ threshold in
F158. That makes this an exploratory comparison. The 640+ results
are still shown. Balanced counts both variants equally. Bits
reports the median shift in half log odds toward the earlier name.

| Start / mask | 0–127 | 128–255 | 256–511 | 640+ | 256–511 balanced / bits | 640+ balanced / bits |
|---|---:|---:|---:|---:|---:|---:|
| 1461 / Full | 128 | 123 | 107 | 52 | 91.80% / 8.6662 | 70.31% / 2.3459 |
| 1461 / Local | 128 | 104 | 0 | 0 | 50.00% / -0.0053 | 50.00% / 0.0000 |
| 1461 / Random | 128 | 104 | 1 | 2 | 50.00% / 0.0085 | 50.78% / -0.0013 |
| 1461 / Capitals | 128 | 120 | 106 | 68 | 91.41% / 9.4011 | 76.56% / 3.2562 |
| 1462 / Full | 127 | 123 | 116 | 63 | 95.31% / 8.8401 | 74.61% / 3.1381 |
| 1462 / Local | 127 | 103 | 0 | 0 | 50.00% / -0.0179 | 50.00% / 0.0000 |
| 1462 / Random | 127 | 103 | 9 | 2 | 53.12% / 0.0077 | 50.78% / -0.0000 |
| 1462 / Capitals | 127 | 120 | 112 | 42 | 93.75% / 10.5123 | 66.41% / 1.5296 |

Both starts retained over 96% of the full reader's count at
256–511. Both beat Local and beat Random by more than ten points
with positive lower bounds. At 640+ one start exceeded Full and
one fell well short. Do not generalize the primary result to longer
distances. The 95% paired percentile intervals resample stories
within each group 5,000 times with seed 162. They do not include
variation over priority permutations or training.

| Start / gap | Gain in points | 95% interval | Share of Full count |
|---|---:|---:|---:|
| 1461 / 0–127 | +0.0 | [+0.0, +0.0] | 100.0% |
| 1461 / 128–255 | +12.5 | [+7.0, +18.8] | 97.6% |
| 1461 / 256–511 | +82.0 | [+75.0, +88.3] | 99.1% |
| 1461 / 640+ | +51.6 | [+43.0, +60.2] | 130.8% |
| 1462 / 0–127 | +0.0 | [+0.0, +0.0] | 100.0% |
| 1462 / 128–255 | +13.3 | [+7.8, +19.5] | 97.6% |
| 1462 / 256–511 | +80.5 | [+73.4, +86.7] | 96.6% |
| 1462 / 640+ | +31.2 | [+23.4, +39.1] | 66.7% |

### Could the query read the entire earlier name directly?

Counts out of 128. These are properties of the pattern shared
by both starts. When a query lacks direct access it may still
receive information indirectly through previous layers.

| Mask | 0–127 | 128–255 | 256–511 | 640+ |
|---|---:|---:|---:|---:|
| Full | 128 | 128 | 128 | 128 |
| Local | 128 | 111 | 0 | 0 |
| Random | 128 | 111 | 0 | 0 |
| Capitals | 128 | 127 | 108 | 78 |

Capitals retained all the earlier name's bytes directly in 108
of 128 primary pairs. Random retained none in that group. Both
versions of each name pair induced **identical position choices**.
The effect depends on the strong match between ASCII capitalization
and this particular task. It does not establish a learned selection
rule or coverage of lower-case names and other writing systems.

## General cost

Validation covers 524,288 open targets in 2,048-byte rows.
Forward milliseconds include selection on 8 × 2,048 FP32 inputs
on a 3090 with TF32 off. Use four warmup batches then the median
of 32 synchronized batches. Reverse arm order on the second
start. The separate [F159](../00159-normalized-cost/README.md)
measurements cover BF16 training and different attention paths.

| Start / mask | Bits/byte | Change | Accuracy | Forward ms |
|---|---:|---:|---:|---:|
| 1461 / Full | 0.70390 | +0.00000 | 84.34% | 17.855 |
| 1461 / Local | 1.23065 | +0.52675 | 74.97% | 12.082 |
| 1461 / Random | 1.12549 | +0.42159 | 76.89% | 13.267 |
| 1461 / Capitals | 1.11640 | +0.41250 | 77.07% | 13.371 |
| 1462 / Full | 0.69878 | +0.00000 | 84.43% | 18.167 |
| 1462 / Local | 1.58878 | +0.89000 | 67.79% | 12.221 |
| 1462 / Random | 1.71126 | +1.01248 | 65.42% | 13.371 |
| 1462 / Capitals | 1.92370 | +1.22492 | 61.34% | 13.396 |

The shorter forward times came with much worse validation loss.
The best explanation is still open. A full reader may rely on a
few specific keys, or need a larger set to maintain the distribution
of attention. [F163](../00163-prefix-keys/README.md) tests the role
of the very first positions within the same budget.

## Verification and reproduction

The inputs reproduced the F158 byte digest. The 32 disjoint nearby
pilots all passed on every reader. All pre-byte scoring controls
passed. Direct sorting matched the packed indices on every variant,
future edits left the scores unchanged and explicit FP64 attention
agreed to 1.36 × 10⁻¹³ in maximum absolute logit error. Full
reproduced all eight prior counts and Local had identical candidate
scores across variants at 640+. The verifier recomputed all candidate
scores independently. Setup and scoring took 52.55 seconds before
verification. The closed exam stayed sealed.

Use the topic environment and the F146 cache with F156 and F158
archives. From this directory run the following after reviewing
the preflight measurements.

```sh
export OUT=/tmp/rebuild-f162/001_landmarks CUDA_VISIBLE_DEVICES=0
make -C ../dev test_all
make test preflight
make run verify page
make -C ../dev test_all
```

[Selection and packed attention](../dev/landmarks.py) · [Reference](../dev/landmark_reference.py) · [Comparison](../dev/name_landmarks.py) · [Offline viewer](../dev/landmark_page.py)
