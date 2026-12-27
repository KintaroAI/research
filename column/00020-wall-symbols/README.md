# 00020 · Can one symbol describe two hidden walls?

**Complete · 2026-12-27** · Source `c/00020` · [Plan](../tasks/00011-wall-symbols.md) · [Model](../dev/wall_symbols.py) · [Verification](../dev/verify_wall_symbols.py) · [Makefile](Makefile)

**The two local learners reached the channel limit in one sweep.** With four IDs
they transmitted both walls. With two IDs they chose a single side, left in one
seed and right in the other. Adding one irrelevant tile reduced both four-ID runs
to 75% move accuracy and one two-ID run to chance.

[Try a message swap](/home/user/data/research/column/exp_00020/001_symbols/comparison.html) · [Recorded codes and outcomes](/home/user/data/research/column/exp_00020/001_symbols/summary.json)

Try **Flip other tile** with a Right command. Then select **Plus top tile**, **2**
IDs and seed **0**. Changing the left tile now changes the prediction for the
right tile as well, even though this learner reaches the two-ID accuracy ceiling.

## Hypothesis and setup

Competition for a limited number of prototypes might produce a useful code on a
local patch. A distractor could consume that capacity. The sender sees the cursor’s
two neighbors on a 3×3 board. The wider variant also sees the tile directly above.
It recruits a prototype for each new input until it fills the channel. Only the
nearest prototype updates by a running mean. Ties favor the earliest ID.

The receiver gets **one integer**, restores both walls, then receives Left or Right
and predicts Move or Stay. Only afterward does the simulator teach it the clean
pair and actual outcome. It learns separate majorities for each wall and each
command per ID. Ties predict open or Move. The sender receives neither command
nor feedback. Discovery order determines ID meanings.

Each sweep shuffles all four wall pairs × two commands × eight decorations. The
top row and bottom center have even wall count in training and odd count at test.
All 32 test boards are new. Every local patch is familiar. We froze learning for
checks after sweeps 1, 4 and 16. Both input widths use identical orders per seed.

## Limits and results

At any fixed decoration, four wall pairs need four distinct pairs of move answers.
With two IDs at most two pairs can match exactly. Each remaining pair costs at least
one wrong move across its two commands. Sending just one side achieves the limits
of 6/8 moves and 2/4 exact pairs. Four IDs can preserve everything. With silence,
balance gives 4/8 moves and 1/4 pairs. An exhaustive code search confirms all three.

Frozen accuracy was identical across the three checks. Each row gives correct counts
at sweep 16. Exact pair counts include the same reconstruction twice, once per
command. The final column counts predictions made during training as the counts
were still changing.

| Sender | IDs | Seed | Left / 32 | Right / 32 | Moves / 64 | Pairs / 64 | Live moves / 64 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Local | 2 | 0 | 32 | 16 | 48 | 32 | 44 |
| Local | 2 | 1 | 16 | 32 | 48 | 32 | 45 |
| Local | 4 | Both | 32 | 32 | 64 | 64 | 64 |
| Plus top | 2 | 0 | 32 | 16 | 48 | 32 | 44 |
| Plus top | 2 | 1 | 16 | 16 | 32 | 16 | 23 |
| Plus top | 4 | 0 | 24 | 24 | 48 | 32 | 41 |
| Plus top | 4 | 1 | 16 | 32 | 48 | 32 | 46 |

## Swapping the evidence

Leave the board and command fixed. Transmit the ID for the board with exactly
one neighbor reversed. On both four-ID local runs, changing the requested square
flipped 64/64 move predictions. Changing the other square flipped 0/64. Only the
intervened square changed in every reconstruction. Both two-ID local runs flipped
32/64 moves on requested changes and 0/64 on other changes. The local gate passed.
Silence, zeroing both sender inputs and averaging over all four independent donor
pairs each gave 50% moves and 25% exact pairs throughout.

The wider sender reveals two failures.

- With four IDs, both seeds encoded the top tile plus one side. Seed 0 changed
  which side it sent depending on the top tile. Seed 1 always sent the right side.
  With two IDs, seed 1 sent the top tile alone.
- With two IDs, seed 0 ultimately sent the left tile. During training, just **one**
  of 1,024 messages departed from that final code. Episode 14 assigned a blocked
  Right command to the other ID. Each ID's decision about Right now rested on a
  single vote. Later balanced sweeps preserved that margin. Swapping the irrelevant
  tile flipped 32/64 move predictions, all on Right commands. Aggregate accuracy
  concealed an unreliable association.

## Limits and next test

This demonstrates a learned communication code given a crop and clear simulator
targets. It leaves visual search and language open. Two example orders establish
possible solutions and failures. They cannot estimate their frequency. A next test
could use delayed scalar feedback to help a wider sender learn which inputs matter.
Keep the swaps to check whether it also drops irrelevant dependencies.

## Reproduction

Run `make test run verify OUT=/tmp/column20` here on CPU with Python 3.10+ and its
standard library. The [tests](../dev/test_wall_symbols.py) check message boundaries,
learning order and controls. The verifier independently rebuilds all 8,192 training
episodes and 13,824 frozen decisions, checks the limits and compares the
[offline viewer](../dev/wall_symbols.html.in) against the JSON. Repeating the run
gave byte-identical JSON.
