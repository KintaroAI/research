# F496 · Replay reproduced head outputs but picked a different winner

**Offline ranking missed. Four substitutions passed the quality bounds.**
[Plan](../tasks/00484-subword-replay.md) · [Checks](../tasks/00484-subword-replay.json)
· [Capture](../dev/subword_replay.py) · [Attention](../dev/subword_policy.py)
· [Ranks](../dev/subword_ranking.py) · [Tests](../dev/test_subword_replay.py)
· [CPU audit](../dev/audit496.py) · Source `9977c31a`, audit `eab3dbd0`
· `exp/00496` · [Scores](/home/user/data/research/llm-fundamentals/exp_00496/001_replay/verified.json)

**Time8 came closest to the original dense attention output.
Recent had the smallest next-word cost among the five alternatives.**
The cheap ranking agreed on six of ten pair orders [4, 8] over all
positions and two [1, 5] in the final quarter. We required eight,
a lower bound above five and the correct winner. The differences
in forecast cost between the leading alternatives are small.

## Try a rule without the model

Use the [F178 replay tool](../../ATTENTION_REPLAY.md) and the
[new pack](/home/user/data/research/llm-fundamentals/exp_00496/001_replay/pack/manifest.json).
The two 4,096-ID inputs together take about 128 MiB for queries,
keys, values, original head outputs and text. Replay needs NumPy
and can run entirely on CPU.

```sh
pack="$HOME/data/research/llm-fundamentals/exp_00496/001_replay/pack"
OPENBLAS_NUM_THREADS=1 python3 llm-fundamentals/dev/attention_replay.py "$pack" \
  --case validation --layer 2 --head 1 --positions 1023,2047,4095 \
  --methods Full,Local,Recent,Mean,Tree,Time8
```

## Measure two different properties

Freeze the 4K DenseLong checkpoint from [F435](../00435-recsa-length/README.md).
No training. The screen uses F257 validation row zero, 64 positions
per head sampled at 64-ID intervals. Report row zero provides a
second diagnostic. All 16 heads see their original inputs, with
rotary position already applied. Pool errors over 1,024 queries
per row, dividing summed squared output change by summed squared
reference magnitude before taking the square root.

Next, substitute each policy in all layers of the frozen FP32
reader, including its effect on subsequent queries and keys.
Score 65,536 actual next IDs on 16 open report windows. Tail
uses the final 1,024 of each. Changed counts first choices that
differed from Full. Lower is better for prediction cost.

| Policy | Validation relative error | Report relative error | Bits per ID | Tail bits | Wrong first choices | Changed |
|---|---:|---:|---:|---:|---:|---:|
| Full | 0 | 0 | 2.05126 | 2.03148 | 35.574% | 0 |
| Local | .43913 | .45852 | 2.06949 | 2.03834 | 35.706% | 4,873 |
| Recent | .10151 | .10630 | 2.05569 | 2.03544 | 35.651% | 2,625 |
| Mean | .34828 | .35916 | 2.05698 | 2.03116 | 35.571% | 3,648 |
| Tree | .09265 | .09829 | 2.05627 | 2.03885 | 35.652% | 2,449 |
| Time8 | .07513 | .08092 | 2.05742 | 2.04210 | 35.652% | 2,346 |

The screen picked the fewest changed choices in exactly the
correct order. This secondary observation suggests it might
measure fidelity more reliably than useful prediction. [F498](../00498-subword-fidelity/README.md)
tests that possibility separately.

Each method keeps the causal part of the current 128-ID block
and the previous block. Local stops there. Of the average 1,860
older positions in the sampled queries, all other replacements
open 120 exactly, in blocks of 32. Recent chooses by time.
Mean, Tree and Time8 rank by agreement with the current query,
reading an average of 27.97 index keys. Mean drops omitted
groups. Recent and Tree retain 13.59 summaries on average.
Time8 reads 108.75 finer summaries. Each summary represents
its number of original positions in the softmax. The streaming
index and the original captured tensors each take linear space.
This is a binary search hierarchy with dense rotary coordinates.
[F499](../00499-recsa-swap/README.md) tests the eight-way RecSA
operator. No speed comparison here.

## How much did it cost?

| Policy | Extra bits [paired 95% interval] | Upper error increase in points | Decision |
|---|---:|---:|---|
| Local | .01823 [.01552, .02093] | .270 | Inconclusive |
| Recent | .00443 [.00279, .00627] | .221 | Passed |
| Mean | .00573 [.00373, .00784] | .093 | Passed |
| Tree | .00502 [.00335, .00681] | .172 | Passed |
| Time8 | .00616 [.00450, .00797] | .200 | Passed |

Upper limits were .02 bits and .5 percentage points. Resample
16 complete windows 5,000 times, seed 4961. All five methods
passed those margins on the tail alone. One checkpoint, one
validation capture, closely related methods and short stories.
This tests compatibility with pretraining and average predictions.
No distant-recall or long-form generation claim.

## Verification

Use [Makefile](Makefile) on GPU 0 with F257, F435 and fresh OUT.
Run `make test preflight`, inspect the controls and admit, then
`make run verify`. To reproduce historical BF16 costs we had to
call cross entropy in the original autocast context. Casting logits
to FP32 first changed scores. All 4,096 controls then matched.
FP32 changed the first window's average by −.000256 bits.

The GPU replacements matched standalone head outputs within
.000001 on both captures and Full within .000005. The first
independent checker multiplied prefix probabilities by all 4,096
values. It stopped at the dimension mismatch. Slicing the value
matrix to the visible prefix fixed the checker. We preserved
the blocked study, requalified and repeated the complete run.
The 12 raw and pack files were byte-identical. Fresh replay,
independent CPU audit and both development suites passed.
