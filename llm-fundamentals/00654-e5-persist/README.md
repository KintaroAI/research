# F654 · Training on four colors kept helping, but individual successes changed

[Explore all ten checkpoints](/home/user/data/research/llm-fundamentals/exp_00654/001_persist/index.html) · [Plan](../tasks/00642-e5-persist.md) · [Artifacts](/home/user/data/research/llm-fundamentals/exp_00654/001_persist/) · [Campaign](../../MEMORY_SIX_HOURS.md)

**Passed both final checks.** At 2,048 updates, the four-color reader
answered **199 of 256** questions about four unused colors correctly.
The red-only reader got **104**. The four-color reader solved 13
complete panels against zero. Eight of those 13 were already correct
at 1,792 updates, spanning five name pairs and all four unused colors.
The cost on red shrank to three answers out of 64.

There is a limit to that persistence. Only **one of the five** unused
panels solved at 1,024 stayed correct at every subsequent observation,
Tim and Rose with a white box. Two others returned by the end. A rising
score can hide earlier losses.

## Which combinations lasted?

We continued [F646](../00646-e5-acquire/README.md) and
[F648](../00648-e5-colors/README.md) from their respective checkpoints.
Each uses four continuous vectors to tell a frozen Qwen reader about
a transfer. Only a small input projection learns from the teacher's
scores on the true sentence. A panel requires all eight answers about
a pair and color, spanning both orders, both verbs and both questions.
An exact tie fails. The last three columns track the varied reader on
unused colors against the preceding observation.

| Updates | Red on red /64 | Varied on red /64 | Red on unused /256 | Varied on unused /256 | Red panels /32 | Varied panels /32 | Kept | Gained | Lost |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0 | 0 | 0 | 0 | 0 | 0 | — | — | — |
| 128 | 34 | 27 | 91 | 74 | 0 | 0 | 0 | 0 | 0 |
| 256 | 34 | 19 | 63 | 73 | 0 | 0 | 0 | 0 | 0 |
| 512 | 46 | 31 | 95 | 127 | 1 | 0 | 0 | 0 | 0 |
| 768 | 47 | 38 | 83 | 132 | 0 | 2 | 0 | 2 | 0 |
| 1,024 | 60 | 48 | 99 | 153 | 0 | 5 | 1 | 4 | 1 |
| 1,280 | 64 | 56 | 109 | 170 | 0 | 6 | 2 | 4 | 3 |
| 1,536 | 64 | 55 | 108 | 168 | 0 | 7 | 5 | 2 | 1 |
| 1,792 | 64 | 57 | 108 | 175 | 0 | 9 | 7 | 2 | 0 |
| 2,048 | 64 | 61 | 104 | 199 | 0 | 13 | 8 | 5 | 1 |

At the final two checkpoints, the weakest red cell had 14 and 15
correct answers of 16. Red panels were 6 and 7 of 8. Red loss stayed
below initialization. All four follow-up checkpoints passed the
original F648 transfer rules. Repeating the first name order solved
zero panels. We required four common successes across at least three
pairs and two colors at the final two observations.

| Final | Red | Blue | Green | Yellow | White | Black | Orange | Pink |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Red-only answers /64 | 64 | 22 | 34 | 28 | 27 | 31 | 26 | 20 |
| Varied answers /64 | 61 | 62 | 62 | 61 | 50 | 55 | 53 | 41 |
| Red-only panels /8 | 8 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Varied panels /8 | 7 | 7 | 7 | 7 | 3 | 5 | 3 | 2 |

## What the comparison can establish

The last four colors supplied no gradients. Input normalization came
from the full training bank. The same eight name pairs and questions
occurred throughout. This is transfer across a changed detail with one
seed, familiar names and a supplied memory address. Nineteen unused
panels still failed. The checkpoints cannot distinguish a short
fluctuation from a permanent loss. Test unseen pairings before using
this interface as a general memory reader.

## Verification

The [admission check](../dev/e5_memory/persist_gate.py) reproduced
all 512 teacher logits and wrong-address checks, both previous outputs,
19 tensors per saved state and both earlier decisions. The [continuation](../dev/e5_memory/persist_colors.py)
preserved AdamW moments and the original 32-request schedules at
learning rate 0.0003. Each run added 851,968 positions in 1,024 updates.
Timed training blocks took 305.3 and 305.6 seconds on one RTX 3090.
Peak allocation was 9.44 GB. Setup and evaluation cost extra.

Both final states replayed exactly. The [CPU audit](../dev/e5_memory/persist_audit.py)
recounted 5,120 decisions per condition from saved top twos. These
retain decision scores, insufficient to recompute full teacher KL.
The viewer passed 100 offline views with 1,000 table rows and 1,280
history cells checked. The closed exam stayed sealed. Study code at
`4b59b53d`. Use the pinned earlier outputs and reader revision.

```sh
cd llm-fundamentals/00654-e5-persist
out=$(mktemp -d)
make setup check OUT="$out"
make train replay audit page OUT="$out"
```
