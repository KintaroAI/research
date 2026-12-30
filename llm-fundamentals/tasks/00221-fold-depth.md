# F233 · Which layer loses the distant name?

**29 December 2026** · [F228](../00228-fold-scatter/README.md)
· [F223](../00223-fold-front/README.md) · [F157](../00157-story-normalized-long/README.md)

## Question

On F228, Fold128 lost 50 and 46 distant name pairs relative
to Dense. Restoring exact attention only in the last layer
tests whether the earlier layers leave enough useful information
to recover those choices. The reciprocal intervention tests
whether the final compressed read remains a bottleneck after
all earlier layers run exactly.

Use the frozen F157 Dense weights, starts 1461 and 1462, 8,192
bytes, FP32, one RTX 3090. F means F223 Fold128 with one full
previous block in layers 1–3 and four in layer 4, plus the
causal part of the current block and count-weighted age bands.
D means the original full causal attention. Change only the
attention function, keeping all projections, positions,
normalization and residual paths. Always run the whole model
from the original input. No location hints, training, new
examples, closed exam or model selection.

| Role | Layers 1 through 4 |
|---|---|
| Controls | DDDD, FFFF |
| Main comparison | FFFD, DDDF |
| Other single-layer substitutions | DFFF, FDFF, FFDF |

Each single-layer substitution restores one full attention
matrix. Count actual legal scores per head because the
compressed fourth layer has a wider local window. Every reader
using D includes quadratic work. These interventions diagnose
where to direct a future limited budget.

## Admission

Pin the [F228](../dev/fold_scatter.py) setup, verified scores,
packed prompts and both F157 checkpoints. Rebuild all four
variants of 256 report stories and the eight disjoint pilots.
Check the coverage groups independently against the F223
membership map. Confirm all 128 medium names fit the last
layer's four previous blocks and the nearest singleton band
adds exactly 28 complete far names at the first answer query.

Reproduce all Dense and Fold128 name scores and paired decisions
on the same device. Reproduce the 32 ordinary F223 report
passages per control and start, windows 256–287 of the original
F146 report stream, allowing small cross-device numerical error.
For every policy and start verify the actual attention selected
by each of the four layers. On all pilots alter the answer
and suffix, check earlier logits stay fixed and later ones
change, and compare full candidate scores with an independent
CPU FP64 reduction. Test the rescue decision on synthetic
threshold, reversal and damaged controls. See the [numerical
limits](00221-fold-depth.json). Stop on a failed check.

## Registered decision

Use the same pairing as F228. For each possible first spelling
score both complete second spellings by teacher-forced log
probability. Count a story only if both strict preferences
follow the supplied name. Keep every story. Define net rescue
as the change in far wins from FFFF divided by DDDD's excess
far wins over FFFF. Report newly gained wins separately from
the original lost pairs recovered and any new losses.

Prioritize the final layer only if **on both starts** FFFD
recovers at least 80% of the net far deficit, loses less than
five percentage points of medium win rate versus FFFF, and
DDDF falls short of 80% far rescue. This requires FFFD to gain
at least 40 and 37 far wins respectively and lose at most six
net medium wins per start. The other three single-layer readers
are descriptive controls for moving the restored layer.
Report any equally effective early layer or interaction. A miss
is negative for that priority rule. Failure to reproduce a
control, an incomplete run or an audit failure is inconclusive.

## Measurements

Report paired wins, gains, losses, median spelling effects,
matching and swapped answer costs for medium and far on both
starts. Compare each intervention to FFFF. Use F228's 5,000
paired whole-story bootstrap draws stratified by page for 95%
percentile intervals on win-rate differences and matching
cost changes. Describe the 640–767, 768–1,023 and 1,024+
byte gaps separately. At the first answer query let c be the
start of its 128-byte block. Group far names by whether their
last byte is inside the nearest singleton band [c−640, c−512)
or earlier. Note any spelling crossing the boundary and count
whole names covered. These strata are descriptive.

Report ordinary bits per byte and changes relative to both
controls. Use 5,000 paired passage draws with seed 233 for
95% intervals against FFFF. Replay every arm in a fresh
process. Require independent full-name costs within 1e−6
bits and ordinary window costs within 1e−7 bits per byte.
Recount paired changes, coverage and the decision separately.
Limit all three stages together to ten GPU minutes.
