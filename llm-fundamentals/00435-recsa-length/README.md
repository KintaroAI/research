# F435 · Training on longer ordinary stories did little for interrupted recall

**Neither reader passed the interruption test. Dense passed local recovery.**
[Plan](../tasks/00423-recsa-length.md) · [Checks](../tasks/00423-recsa-length.json)
· [Training](../dev/recsa_continue.py) · [Analysis](../dev/recsa_length.py)
· [Tests](../dev/test_recsa_length.py) · [CPU audit](../dev/audit435.py)
· Source `7a4952ad` · `exp/00435`
· [Scores](/home/user/data/research/llm-fundamentals/exp_00435/001_length/verified.json)

**The dense reader learned to follow a nearby clue at the end
of a 4K context. It never recovered a clue across an interruption.**
The chronological tree retained more local pairs at 16K but
solved just one interrupted case there and one at 4K.

## Matched practice

Continue each [F420](../00420-recsa-adapt/README.md) reader from
800 updates with 16,384 more steps on 67,108,864 TinyStories training
targets. Short resets context four times as often as Long. The target
stream and schedule are identical. Keep the tree poolers frozen. Use
the [F433](../00433-recsa-backward/README.md) training kernel. Choose
the terminal checkpoint independent of any probe results.

| Attention | Length | Original /512 | Base /128 | 4K before | 4K between | 16K before | 16K between |
|---|---:|---:|---:|---:|---:|---:|---:|
| Dense | 1,024 | 367 | 80 | 26 | 0 | 1 | 0 |
| Dense | 4,096 | 386 | 86 | 78 | 0 | 17 | 0 |
| Tree | 1,024 | 360 | 81 | 78 | 0 | 72 | 0 |
| Tree | 4,096 | 341 | 78 | 69 | 1 | 63 | 1 |

All columns from Base onward use the same 128 edited stories
from [F431](../00431-recsa-distance/README.md). Both swaps must be
correct. Extra text goes **before** the story or **between** the
name and the question. Longer training gained Dense 52 intact pairs
[41, 63] at 4K and cost the tree nine [−19, 1]. Across the 256
interrupted inputs at 4K the Long tree opened the original group
in at least one head at the final query only six times. The Short
tree did so twice. These are direct openings. Earlier tokens may
have carried information to the question indirectly.

## Ordinary language modeling

| Attention | Practice | At 1K | At 4K | Last 1K of 4K | Training seconds |
|---|---|---:|---:|---:|---:|
| Dense | Short | 2.05995 | 3.36708 | 4.60971 | 222 |
| Dense | Long | 2.08983 | 2.05145 | 2.03152 | 272 |
| Tree | Short | 2.11492 | 2.12121 | 2.11354 | 612 |
| Tree | Long | 2.12868 | 2.11559 | 2.09278 | 577 |

Bits per ID on 65,536 open report targets. Long saved 2.57819
[2.51501, 2.64980] on the dense tail and .02075 [.00876, .03387]
on the tree tail. Only Dense also gained ten nearby wins. Brackets
are paired 95% bootstrap intervals over stories or windows, 5,000
draws with seed 4352. Timing on a shared 3090 is for budgeting only.

## Checks and limits

Use [Makefile](Makefile), GPU 0, F433 and F431 inputs, F146 CACHE
and a fresh OUT. Run `make test preflight`, inspect and admit, then
`make run verify`. All six preflight groups passed. Fresh-process
verification matched validation, scores and openings at each required
checkpoint, followed by independent CPU verification of all schedules
and outcomes. Both development suites passed.

One seed and reused development stories. Training sees ordinary text,
including material seen by earlier checkpoints. It gives no particular
reason to resume a story after unrelated text. [F446](../00446-recsa-resume/README.md)
tests that behavior explicitly with matched practice.
