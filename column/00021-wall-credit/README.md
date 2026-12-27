# 00021 · Which inputs deserve the channel?

**Complete · 2026-12-27** · Source `c/00021` · [Plan](../tasks/00012-wall-credit.md) · [Model](../dev/wall_credit.py) · [Verification](../dev/verify_wall_credit.py) · [Makefile](Makefile)

**One correctness bit per trial episode helped select useful inputs when each candidate
got a fresh receiver.** Both channel sizes reached their limits with zero false flips.
Keeping the receiver's votes throughout broke both tests. In one case, the only
candidate capable of perfect prediction earned the **lowest** live score.

[Reassign the rewards](/home/user/data/research/column/exp_00021/001_credit/comparison.html) · [Recorded codes, votes and decisions](/home/user/data/research/column/exp_00021/001_credit/summary.json)

Select **Continuous**, **4 IDs** and **seed 1** in the viewer. Click **Next assignment**
once. Giving the winning score to the third candidate improves the team's move
accuracy from 75% to 100%. The receiver starts deployment with exactly the same votes.

## Hypothesis and budget

[Column 20](../00020-wall-symbols/README.md) showed that an extra pixel can occupy
a scarce symbol. Here a sender sees the left and right neighbors of a cursor and
the irrelevant tile above it. Can movement feedback identify a useful subset?

The sender tries every single coordinate for two IDs and every pair for four IDs.
Each of three gates gets 64 episodes. Within each gate, local prototypes acquire IDs
in discovery order. The receiver gets one ID, restores both walls, then learns the
command and predicts Move or Stay. The simulator teaches it the true walls and move.
The sender gets one bit saying whether the move prediction was right. It never gets
the command, wall targets or receiver counts.

After 192 trials the gate with the most successes sends the remaining 832 messages.
There were no ties for first place. Each path uses 1,024 messages and receiver
updates, and 192 return bits. For the control we permute which gate gets each
64-bit stream. The mean weights all six assignments equally, including identity.
The trials stay fixed. Each winner continues once on the same future stream.

A **fresh** receiver clears its counts at each trial boundary and after the choice.
The **continuous** receiver keeps every vote. Neither sees which gate is active.
We use the same two seeds and 64-episode sweeps as Column 20. Frozen tests cover
all four wall pairs, both commands and eight new backgrounds. Every local input
is familiar. Silence, independent messages and hiding both walls each gave 50%
move accuracy and 25% exact pairs throughout.

## Results

Frozen scores with real credit were identical at sweeps 4, 8 and 16. Each entry
counts successes or changes out of 64. Each board contributes both commands.
To test a flip, hold the board and command fixed and send the ID obtained by
reversing only the commanded wall, the other wall or the top tile.

| Receiver | IDs | Seed | Chosen inputs | Moves | Exact pairs | Asked flips | Other flips | Top flips |
|---|---:|---|---|---:|---:|---:|---:|---:|
| Fresh | 2 | Both | Right | 48 | 32 | 32 | 0 | 0 |
| Fresh | 4 | Both | Left + Right | 64 | 64 | 64 | 0 | 0 |
| Continuous | 2 | Both | Left | 48 | 32 | 32 | 32 | 0 |
| Continuous | 4 | 0 | Left + Right | 64 | 64 | 64 | 0 | 0 |
| Continuous | 4 | 1 | Right + Top | 48 | 32 | 32 | 16 | 16 |

| IDs | Fresh moves | Continuous moves | Permuted mean in either regime | Unfiltered reference |
|---|---:|---:|---:|---:|
| 2 | 75% | 75% | 66.7% | 62.5% |
| 4 | 100% | 87.5% | 83.3% | 75% |

Both regimes beat the permutation mean across seeds. Only the fresh receiver met
the full criteria in both seeds. The unfiltered reference reproduces Column 20's
wider sender and continuous receiver. Permutations isolate the effect of correct
credit under a fixed reset schedule.

## Two distinct failures

**Stale votes.** In both continuous two-ID runs, only the left tile determined the
message after selection. The earlier Right trial left a margin of 16 votes per ID
for Right commands. Every new balanced sweep added equal numbers of Move and Stay
votes for those commands. The margin never shrank. Changing the left tile flipped
every prediction about the right tile. The aggregate score was still optimal.

**A poor trial hid a good code.** In continuous four-ID seed 1, Left + Top earned
41/64, Right + Top 46/64 and Left + Right just 16/64. Earlier symbol meanings
interfered with learning the new ones. With fresh counts the same Left + Right
trial earned 60/64. Keeping the continuous receiver and assigning the winning score
to Left + Right reached 64/64 on held-out commands after one more sweep.

The experiment explicitly enumerates three gates and uses clean receiver targets.
Both seeds happened to try Left + Right last. These results leave order sensitivity
and scaling open. The next useful comparison is to let the receiver adapt before
credit starts accruing, while separately checking whether old votes still dominate
commands for which new evidence is balanced.

## Reproduction

Run `make test run verify OUT=/tmp/column21` here on CPU with Python 3.10+ and its
standard library. The [tests](../dev/test_wall_credit.py) cover feedback and channel
isolation. The verifier reconstructs 25,600 training episodes and 53,760 frozen
queries, checks all 48 credit assignments and compares the [viewer](../dev/wall_credit.html.in)
with the JSON. A second run gave byte-identical JSON. The unfiltered traces and
shared checks at sweeps 4 and 16 matched the archived Column 20 data.
