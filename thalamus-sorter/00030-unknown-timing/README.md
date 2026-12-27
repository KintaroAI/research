# ts-00030 · Hidden neighbors without a known change time

**Complete · 2026-12-27** · Source `exp/ts-00030` · [Plan](../tasks/00004-unknown-timing.md) · [CPU model](../dev/unknown_timing.py) · [Reproduce](Makefile)

**Counting when two signals change together found their hidden connections across a wider range
of speeds than a fixed correlation window.** On balanced recordings lasting 16, 64 or 128 rows
per regime on average, it recovered all 64 parent pairs on both seeds. Jointly shuffling the
same sender and receiver rows gave zero correct pairs. The effect depends on the task. Pooled
correlation won when one regime predominated and changes were rapid. All shortlists struggled
with completely fair, independent inputs.

[Change the pace and inspect the scores](/home/user/data/research/thalamus-sorter/exp_00030/001_unknown_timing/comparison.html)
· [Counts and schedules](/home/user/data/research/thalamus-sorter/exp_00030/001_unknown_timing/summary.json)
· [Learned pairs, candidate sets and tables](/home/user/data/research/thalamus-sorter/exp_00030/001_unknown_timing/evidence.json)

## One bit of history per edge

[ts-00029](../00029-hidden-neighbors/README.md) divided the recording where the density changed.
This time every change falls inside the fixed windows. We also tested a rule that uses no window
boundaries. For each sender and receiver, remember whether they agreed on the last observation.
Count how often they agree twice in a row **or** disagree twice in a row. This is exactly equivalent
to counting occasions when both flip or both stay put. One previous bit and a running count suffice
for this score.

The rule has a special advantage in this world. A receiver lights up when its two real inputs
differ. For a real input, agreement with the receiver means the **other** input was off. While
the probability of lighting stays at 25% or 75%, that other input repeats with probability
0.75² + 0.25² = 62.5%. Across a density change it repeats with probability 37.5%. Frequent changes
erode the advantage. At a constant 50% density, a real input's agreement repeats only half the time.

The streaming score ranks candidate edges. We still use the complete training histories to fit
the final tables. This simulation tests discovery within a recording. It does not implement a
continually adapting network or prove that the rule recovers arbitrary causal links.

## Exact pairs out of 64

Each entry gives seeds 30001 and 30002 in that order. The four ordered columns reuse the same
training examples within each seed and density share. The shuffle keeps every input and its
corresponding output together. Its score is a common control for the four speeds.

| Dense share | Method | 4 rows | 16 rows | 64 rows | 128 rows | Shuffle |
|---|---|---:|---:|---:|---:|---:|
| 50% | Pooled | 2 / 0 | 2 / 0 | 2 / 0 | 2 / 0 | 2 / 0 |
| 50% | Window 8 | 2 / 2 | 61 / 63 | 64 / 64 | 64 / 64 | 1 / 1 |
| 50% | Window 32 | 1 / 2 | 1 / 0 | 64 / 64 | 64 / 64 | 1 / 1 |
| 50% | Window 128 | 1 / 1 | 0 / 0 | 4 / 0 | 64 / 64 | 0 / 2 |
| 50% | One step | 57 / 56 | 64 / 64 | 64 / 64 | 64 / 64 | 0 / 0 |
| 75% | Pooled | 64 / 64 | 64 / 64 | 64 / 64 | 64 / 64 | 64 / 64 |
| 75% | Window 8 | 11 / 14 | 63 / 64 | 64 / 64 | 64 / 64 | 25 / 21 |
| 75% | Window 32 | 45 / 45 | 57 / 58 | 64 / 64 | 64 / 64 | 49 / 54 |
| 75% | Window 128 | 64 / 64 | 63 / 64 | 64 / 64 | 64 / 64 | 64 / 64 |
| 75% | One step | 59 / 51 | 64 / 64 | 64 / 64 | 64 / 64 | 22 / 21 |

At the fastest balanced setting the one-step method predicted **94.50% and 93.79%** of bits
on fresh fair inputs, versus 50.08% and 50.29% after shuffling. At all three slower speeds
its predictions were exact on both seeds and both density shares. At 75% dense and the fastest
pace, predictions fell to 96.10% and 89.84%. Here pooling reached 100% even when shuffled.
Unequal time in the regimes leaves a net correlation over the entire recording.

**Decision.** One step passed 15 of the 16 [predeclared checks](../tasks/00004-unknown-timing.md#gates)
across speed, density share and seed. It met the requirement of at least three of four speeds
in each group. Its one failure was 51 pairs versus 64 pooled, beyond the permitted eight-pair
loss. Window 32 passed 10 of 16 and missed the requirement on balanced inputs in both seeds.
Window 8 was a strong descriptive alternative at 16 rows. At four rows every fixed width failed
on balanced inputs. No width was chosen using the test rows.

## Controls and costs

- In stationary fair AND all methods recovered every pair. In stationary fair XOR they recovered
  between zero and three pairs. For independent outputs, all held-out scores, including shuffled
  runs, fell between 49.70% and 50.46%.
- In every deterministic condition, the exact pair count equaled the count of receivers offered
  both true parents. Errors arose from missing candidates. The local table succeeded whenever
  both parents survived selection.
- Each method scores 64 individual inputs per receiver. Pooled uses one correlation per edge,
  windows of 8, 32 and 128 use 64, 16 and 4 correlations respectively, and one step uses 511
  adjacent comparisons. The implementation packs binary observations into integers. These
  different operations are not wall-clock speed estimates.
- Every method selects eight candidate inputs and fits all 28 unordered pair tables by majority
  vote. Missing entries and ties give zero. Lower anonymous indices resolve tied scores. We use
  the [same local fitting routine as ts-00029](../dev/hidden_neighbors.py).

## Setup and scope

For each seed, randomly permute the 64 sites on a ring and independently shuffle their receivers.
A receiver depends on two adjacent sites. Only paired signal histories enter the learner. No
positions, density labels, change times or true parents are supplied. Draw 512 training rows
per collection. At each row, inputs light independently with probability 25% in the sparse
regime and 75% in the dense regime. Vary both durations around their prescribed means, preserving
the total share exactly. Rotate the schedule by an odd offset so every switch misses the fixed
window boundaries. Fit anew for each order and evaluate with learning off on 1,024 new rows
of independent 50% inputs, scoring all 65,536 receiver bits.

The signals share a global regime. This is a synthetic two-seed screen with matched re-orderings
and shared test rows. The 16 timing conditions are dependent. A next test would vary local groups
independently and include unrelated signals with their own tendency to stay unchanged. Counting
joint silence could otherwise reward an irrelevant neighbor.

## Reproduction

From this directory, use Python 3.10 or newer and the standard library.

```bash
make test
make verify
make run OUT=/tmp/ts30-copy
make verify OUT=/tmp/ts30-copy
```

The default verification uses `~/data/research/thalamus-sorter/exp_00030/001_unknown_timing/`.
It regenerates the scores, learned models, [offline comparison](../dev/unknown_timing.html.in)
and checksums in memory and compares each byte. An [independent recount](../dev/check_unknown_timing.py)
checks 10,485,760 predicted bits, including controls. It also compares all 2,048 streaming
shortlists with a calculation from sender and receiver flips. The [tests](../dev/test_unknown_timing.py)
cover scheduling, synchronized shuffling, equal candidate budgets, individual scores and decision
thresholds. Plain `make run` chooses a new numbered output path.
