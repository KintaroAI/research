# F155 · Do the longest cues need to come first?

**Complete · 29 December 2026** · Report `exp/00155` · Training source `05668203` · [Plan](../tasks/00143-cue-order.md) · [Implementation](../dev/cue_order.py) · [Makefile](Makefile)

**Only the descending order passed on all four starts before
single-digit practice.** It recovered 1,531–1,536 of 1,536 remote
digits. Reversing the order passed on zero starts and alternating
passed on one. The alternating order tied the descending order
on that start, so no schedule won by the required ten points
over both alternatives on every start.

**After 480 updates on single digits, all 12 fits scored 1,536/1,536.**
All still passed at the end. Descending order was unnecessary for
final recall in this comparison.

[Explore all starts, delays and digit errors](/home/user/data/research/llm-fundamentals/exp_00155/001_order/comparison.html) · [Scores](/home/user/data/research/llm-fundamentals/exp_00155/001_order/scores.json) · [Decision](/home/user/data/research/llm-fundamentals/exp_00155/001_order/decision.json) · [Admission](/home/user/data/research/llm-fundamentals/exp_00155/001_order/setup.json)

## The same batches in three orders

[F150](../00150-thin-cue/README.md) gave the reader 29.4 times as
many answer bytes when it practiced on repeated digits first.
Here every fit for a given start saw the same 960 batches before
single-digit practice. Only their order changed.

* **Thin** trained for 480 updates with 128 copies of the answer,
  then 480 with 16 copies. This repeats F150.
* **Swap** trained on the same two sequences in reverse order,
  keeping the order within each sequence.
* **Mix** alternated one batch of 128 copies with one batch of
  16, starting and ending with exactly the same batches as Thin.

Each new 2,048-byte uppercase filler ended in a question mark.
A contiguous run of one digit replaced filler within block 1,
5 or 9 counting from one, with 128 bytes per block. Each update
used all eight answers 0–7 in shuffled order, sharing every other
byte. The eight digit logits at the question mark gave the loss
before the update. Each repeated length had 160 batches per block.

After 960 updates, every fit had seen 552,960 answer bytes, 7,680
labels and 15,728,640 input bytes. From update 961 onward we gave
all orders the same 1,440 singleton batches in the same sequence.
This brought each fit to 564,480 answer bytes, 19,200 labels and
39,321,600 input bytes. No probe influenced training.

## What changed before singleton practice

The primary endpoint at update 960 tests **one digit**. Each
cell gives correct answers out of 1,536 and the weakest distance
out of 512 in parentheses. A pass required 461 at every distance.
Bold marks a pass.

| Start | Thin | Swap | Mix | Thin minus Swap, points | Thin minus Mix, points |
|---|---:|---:|---:|---:|---:|
| 1471 | **1,536 (512)** | 472 (145) | **1,536 (512)** | 69.27 | 0.00 |
| 1472 | **1,536 (512)** | 750 (246) | 1,293 (413) | 51.17 | 15.82 |
| 1551 | **1,531 (509)** | 1,223 (380) | 1,406 (458) | 20.05 | 8.14 |
| 1552 | **1,536 (512)** | 822 (252) | 1,050 (269) | 46.48 | 31.64 |

On 1551, Mix scored 91.5% overall but missed block 5 by three
answers. The registered margin of 154/1,536 separated Thin from
Swap on every start. Against Mix it held only twice.

The checkpoints show why it helps to test both the practiced cue
and the shorter one. Under Swap, singleton recall **fell on all
four starts** during practice with the longest cues. All four
learned to read 128 copies perfectly by update 960. On 1472,
both repeated lengths stayed perfect while singleton recall fell
from 1,536 to 750. The reader answered 1 for every instance of
digits 3, 4, 5 and 6.

| Swap start | One digit at 480 | One digit at 960 | 16 copies at 480 | 16 copies at 960 |
|---|---:|---:|---:|---:|
| 1471 | 992 | 472 | 1,244 | 884 |
| 1472 | 1,536 | 750 | 1,536 | 1,536 |
| 1551 | 1,529 | 1,223 | 1,536 | 1,482 |
| 1552 | 1,373 | 822 | 1,536 | 1,518 |

Thin and Mix scored perfectly on both repeated lengths at 960.
Swap 1471 was the only fit to miss the repeated-cue floor. Its
weak singleton score cannot isolate transfer of an acquired skill.
The 480-update readings show what each reader could do then.
Exposure first matched at 960.

## What survived common practice

Thin passed from 960 through the end on all starts. Mix did so at
1471. All other fits first passed **and stayed above the floor**
from 1,440 onward. Some lost individual answers temporarily. At
1,920 on 1551, Thin and Mix scored 1,466 and 1,497. Both recovered
to 1,536. At the secondary endpoint of 2,400, the only errors were
two for Thin and one for Swap at 1471. Erasing the older summaries
gave identical logits within each set and exactly 64/512 at every
distance, for every fit, at both endpoints.

The gap before singleton practice is specific to these three
orders. Reversing the chunks changes recent practice and filler
order. The comparison leaves open how much of the effect depends
on the length of the last uninterrupted run. The task has one
distinct digit in synthetic filler. Selecting among several digits
or following names in prose remains untested here.

## Checks and costs

All 50 admission checks passed. We independently regenerated the
12 update streams including every permutation, label and common
ending. Held probe 155999 had 64 fresh fillers per distance. Each
gave eight paired outcomes at all three lengths. Across training
and that probe there were 9,792 distinct suffixes, counting each
shared set once. No fresh probe suffix matched any prior probe.
The oracle recovered every answer, a rotated answer scored zero
and the suffix alone scored 12.5%. GPU edits to future bytes changed
no earlier logits. Projection and attention reference errors stayed
below 9 × 10⁻¹⁶ including gradients.

We reproduced all 16 sets of archived decisions on F150's original probe.
On the [fresh probe](/home/user/data/research/llm-fundamentals/exp_00155/001_order/prior.json)
both archived Thin Dense and Exact controls were perfect, and Local
and erased Cross scored 12.5%. The archived Thin Cross checkpoints
scored 1,500 and 1,516 at 960, then 1,536 on both at 2,400. Archived
Direct Cross scored 956 and 1,337 at the end. The fresh fits used
identical starting weights and training bytes to F150 Thin on
1471 and 1472. Recorded losses [differed](/home/user/data/research/llm-fundamentals/exp_00155/replay.log)
by the first log at step 40. Both reproduced the passes. The source
of this numerical variation is unresolved.

All fits used [F143](../00143-crossed/README.md)'s Cross at width
256 with four layers, packed projections, exact nearby blocks and
four pooled ranges. It has 1,643,008 parameters. Each forward pass
per input costs 3,221,225,472 projection and feedforward MACs,
824,180,736 attention MACs and 65,536 readout MACs plus pooling.
We used BF16 Flash attention, FP32 weights and fused AdamW at
0.001, betas 0.9 and 0.95, decay 0.05 and gradient clipping at 1.
Weights and optimizer moments continued across chunks.

The 28,800 updates took 539 seconds including synchronization,
excluding transfers and probes. Median time was 18.80 ms per
update across fits on the shared host. The 144 main probe checks
used 27,648 forward calls for 221,184 decisions before replay.

## Reproduction

Use the LLM environment with PyTorch 2.10.0+cu128, NumPy 2.4.2
and PCI-order device 0 (RTX 3090). The Makefile reads the F150
archive by default. This run used its identical local files,
verified against the registered manifest. Check setup before
admitting a new run.

```sh
cd llm-fundamentals/00155-cue-order
out=$(mktemp -d)/001_order
make preflight OUT="$out"
# After admission
make run verify page OUT="$out"
```

The [audit](../dev/cue_order_verify.py) reproduced every probe
decision from the initial weights and 60 checkpoints. This is
a self-review using separate draw and scoring code with the
same F143 inference. The two topic test runs and 14 Python tests
passed. Browser checks matched all 288 singleton scores, 288
repetition and erasure scores and 576 per-digit counts. The
closed exam stayed sealed.

[Setup log](/home/user/data/research/llm-fundamentals/exp_00155/pilot.log) · [Training and replay](/home/user/data/research/llm-fundamentals/exp_00155/main.log) · [Per-digit results](/home/user/data/research/llm-fundamentals/exp_00155/summary.log) · [Browser checks](/home/user/data/research/llm-fundamentals/exp_00155/browser.log) · [Archive checksums](/home/user/data/research/llm-fundamentals/exp_00155/results.sha256)

**Proposed next test.** Reserve the same last 120 batches of
16 copies for all orders. Rearrange the preceding 840 batches,
then measure single digits immediately before and after this
shared ending. This would separate recent practice from earlier
ordering at equal total exposure.
