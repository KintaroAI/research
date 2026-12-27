# F00097 · How much of a story learner needs to change?

**2026-12-27 · Small map passed once and missed on confirmation** · Source `exp/00097` (`466e2060`) · [Plan](../tasks/00085-branch-size.md) · [Code](../dev/branch_size.py) · [Reproduce](Makefile)

**The 729-weight letter map learned an i/o swap quickly in both training orders.** Compared with
the full copy, it cost 0.02539 extra bits per character on held-out stories in the first order and
0.07298 in the second. The limit was 0.03. For reversed words, even the best smaller branch
trailed the full copy by at least 0.6785. This pilot gives no consistent replacement for the
full copy across the two starts.

[Compare all five checkpoints](/home/user/data/research/llm-fundamentals/exp_00097/comparison.html) · [All scores](/home/user/data/research/llm-fundamentals/exp_00097/summary.json) · [Audit](/home/user/data/research/llm-fundamentals/exp_00097/audit.json)

## One change at a time

Start with [F64](../00064-local-split/README.md)'s final Winner pair from seed 2701. SG learned
Shakespeare then GPT-4 stories. GS reversed that order. Supply the fork before the third text
and assign every new excerpt to a branch of the story specialist, Live for SG and Saved for GS.
Freeze both originals and their optimizers. The Frozen arm uses the story specialist unchanged.
Unlike F96, all trainable branches start fresh AdamW, including the full copy.

Use [F87](../00087-smaller-shifts/README.md)'s first 512 GPT-3.5 story excerpts, permutation
2703, 128 targets each. Keep plain spelling, swap i and o, or reverse letters within each
word before slicing the contiguous text into excerpts. Apply the same change to the new open
test. The swap changes 6,914 training targets. Reversal changes 42,532 and starts much harder.
It tests a change that one fixed character substitution cannot express. We cannot isolate
the effect of order from the size of the disruption.

The map starts at identity and linearly combines 27 frozen embedding rows for lowercase letters
and space. Use these same rows for reading and writing, retaining all 256 logits. Vectors can
change only biases and normalization parameters. The final block has its own attention,
feedforward and normalization parameters. All branches begin with the same forecasts.

Each trainable option tried two rates through update 128, selected the lower cumulative loss
before updates and continued that trajectory. The [plan](../tasks/00085-branch-size.md) fixes
the rates and the 0.03 tolerance. Early scores, the first 128 contributions to the cumulative
mean and the routing history describe the selected path retrospectively. No probe score or
return entered this choice. All conditions ran again in GS because the SG map passed on i/o.

## Acquisition

Mean bits per character, lower is better. Each cell shows **cumulative incoming / held-out**
loss for the assigned branch at 512 updates. The full copy had to improve the held-out score
over Frozen by more than 0.03. It did so in all six cases. A smaller branch had to be within
0.03 of full or better on both numbers and meet the old-probe tolerance.

| Text | Order | Frozen | Map | Vectors | Final block | Full |
|---|---|---|---|---|---|---|
| Plain | SG | 2.04435 / 2.04157 | 2.09445 / 2.10688 | 2.01189 / 2.00666 | 2.00578 / 1.99953 | 1.97558 / 1.97378 |
| Plain | GS | 2.01615 / 2.01780 | 2.05830 / 2.05645 | 1.99176 / 1.98657 | 1.98417 / 1.98041 | 1.95569 / 1.94838 |
| i↔o | SG | 3.05788 / 3.06419 | **2.18567 / 2.10812** | 2.56441 / 2.42916 | 2.52030 / 2.31927 | 2.19572 / 2.08273 |
| i↔o | GS | 2.93264 / 2.94901 | 2.11146 / 2.05908 | 2.46773 / 2.34573 | 2.44532 / 2.28220 | 2.10900 / 1.98610 |
| Reversed | SG | 6.08115 / 6.07555 | 3.39314 / 3.08825 | 3.81045 / 3.40038 | 3.67014 / 3.02936 | 2.76217 / 2.35084 |
| Reversed | GS | 5.73116 / 5.71326 | 3.28639 / 3.15909 | 3.81015 / 3.41429 | 3.66884 / 3.06753 | 2.77271 / 2.37204 |

On ordinary stories the final block narrowly missed on different measures. It trailed on
incoming loss by 0.03021 in SG and held-out loss by 0.03203 in GS. The same 0.03 cutoff
also decides a close race between the letter map and the full copy in the SG swap.

| i↔o held-out loss | 16 | 32 | 64 | 128 | 512 |
|---|---:|---:|---:|---:|---:|
| SG map | 2.83271 | 2.59580 | 2.33846 | 2.15622 | 2.10812 |
| SG full | 2.73742 | 2.53735 | 2.36469 | 2.24164 | 2.08273 |
| GS map | 2.52362 | 2.28750 | 2.13986 | 2.09237 | 2.05908 |
| GS full | 2.62441 | 2.46501 | 2.31407 | 2.19290 | 1.98610 |

At 128 the map was ahead in both orders. A supplied inverse swap reproduced the frozen
specialist's ordinary test score within 0.000002 per target. In SG that reference (2.04157)
beat both learned branches. In GS even the reference (2.01780) trailed full by 0.03170.
The difference could involve both map optimization and adaptation to ordinary stories.
These trials establish no minimum parameter count.

An [exploratory inspection](../dev/inspect_symbol_map.py) after scoring examined the largest
coefficient in each of the 27 rows. At 16, 32 and 64 updates these choices still gave the
identity in both orders. At 128 and 512 all 27 choices matched the exact inverse swap.
Replacing each row with a one at that index and zeros elsewhere would therefore give the
supplied inverse scores above. This [check](/home/user/data/research/llm-fundamentals/exp_00097/map-audit.json)
uses saved coefficients only. The planned decisions use the learned continuous map throughout.

## Retention and access

The causal readout uses a fixed three-slot structure, with the third slot repeating the story
specialist in Frozen. Each open probe starts with probabilities ¼, ½, ¼ on the story specialist,
the other original and the branch. Switch probability is 1/256 per target, divided equally
between the alternatives. None of these weights change the training assignments.

**The old-probe cutoff cannot reject any branch here.** After training we computed a ceiling
by assigning zero probability to the true target on the third slot throughout each probe.
The total probability sums nonnegative contributions from every path through the slots.
Removing all paths through the third slot gives the lowest possible probability, hence the
largest cost. Even that increase over Frozen is under 0.00454 on every old probe.

| Maximum possible increase | Original S | Later S | Original G | Later G |
|---|---:|---:|---:|---:|
| SG | 0.00212 | 0.00217 | 0.00372 | 0.00361 |
| GS | 0.00110 | 0.00084 | 0.00453 | 0.00438 |

The first actual return carries the history from the incoming stream. On i/o the new branch
held over 99.5% initial weight for both map and full. The [F89](../00089-parent-returns/README.md)
fresh story was scored before any practice. The single 128-target excerpt is a diagnostic,
reused across arms. All four changes relative to Frozen exceeded 0.03.

| First G after i↔o | Frozen | Map | Full | Map minus Frozen | Full minus Frozen |
|---|---:|---:|---:|---:|---:|
| SG | 2.07080 | 2.12343 | 2.11689 | +0.05263 | +0.04609 |
| GS | 2.21799 | 2.26517 | 2.25469 | +0.04718 | +0.03669 |

## Cost and checks

| Branch | Private weights | AdamW bytes | Median training seconds |
|---|---:|---:|---:|
| Map | 729 | 5,836 | 5.95 |
| Vectors | 3,072 | 24,648 | 5.94 |
| Final block | 197,760 | 1,582,120 | 4.13 |
| Full | 562,176 | 4,497,536 | 7.07 |

Private counts describe what must be saved over the original. AdamW bytes cover the winning
trial's moments and clocks. The implementation keeps full working copies and both trials
in memory. Times include 640 training updates, initialization and snapshots per option,
excluding probe scoring. Medians cover six conditions on one RTX 4090. The whole run took
225.9 seconds. The map saved substantial storage but took longer than the final block.

From this directory run `make test run verify inspect page OUT=/tmp/F97-copy` in the topic
environment with GPU 1 and the F64, F87 and F89 archives. Use an empty output directory.
The original plan was committed at `f6facb92`. The [training script](../dev/branch_size.py)
matches the recorded SHA-256 and commit `8bd83ec5`. All five [tests](../dev/test_branch_size.py)
passed. They cover changed tensors, identity, the inverse mapping, the router and decisions.

The [audit](../dev/verify_branch_size.py) rebuilt each selected checkpoint over the frozen
model and rescored all open probes and first returns. A separate implementation of the causal
filter reproduced the routed scores. It checked both rate traces, matched the next pre-update
forecast at each saved intermediate state and reproduced all six decisions. This verifies
saved measurements without repeating the optimization. Input hashes matched F64, F87 and
F89. No 128-character match was found between the transformed training and test text.
The closed exam stayed sealed. The [offline viewer](../dev/branch_size_page.py) passed
checks on all 36 panels and 150 held-out readings at three browser widths.

## Next

Test the discrete map prospectively once the largest coefficients agree on a permutation
for several consecutive readings. Compare the continuous and discrete maps on fresh excerpts
and measure the extra benefit of adapting to plain stories separately. Include multiple
fresh first returns. The long probes above cannot distinguish the cost of delayed access.
