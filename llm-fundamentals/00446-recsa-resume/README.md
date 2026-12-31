# F446 · Practice across breaks damaged intact stories

**Both readers missed recovery and extension.** [Plan](../tasks/00434-recsa-resume.md)
· [Checks](../tasks/00434-recsa-resume.json)
· [Examples](../dev/recsa_practice.py) · [Training](../dev/recsa_tutor.py)
· [Scoring](../dev/recsa_resume.py) · [Tests](../dev/test_recsa_resume.py)
· [Audit](../dev/audit446.py) · Source `9d65f4f3` · `exp/00446`

The dense reader recovered 32 interrupted pairs at 4K. That met
the recall count but lost 34 intact pairs against matched practice.
The chronological tree recovered seven and lost 37. Neither
generalized to a 16K break.

## Matched training

Start from each [F435](../00435-recsa-length/README.md) Long
checkpoint and use the same 32,768 earlier/later name pairs
from F441 training material. Each step predicts 4,096 subwords,
giving 128 extra copies of the loss at the later mention. Intact
leaves the story together. Resume moves 128–3,072 unrelated
subwords into the story at least 24 tokens from either mention.
The answer, its position and token multiset stay identical.
No split marker or address hint. Same AdamW schedule for all four
models. Tree pooling weights stay fixed. Each continuation trains
on 134,217,728 targets. One stream and no closed exam.

## Recall

Both edited names must win. Original covers 512 questions.
All other columns cover the same 128 pairs. At 1K there is no
extra text. Lead adds it before the story, Gap between mentions.

| Reader | Practice | Original | 1K | Lead 4K | Gap 4K | Lead 16K | Gap 16K |
|---|---|---:|---:|---:|---:|---:|---:|
| Dense | Start | 386 | 86 | 78 | 0 | 17 | 0 |
| Dense | Intact | 398 | 93 | 85 | 0 | 7 | 0 |
| Dense | Resume | 335 | 73 | 51 | 32 | 1 | 0 |
| Tree | Start | 341 | 78 | 69 | 1 | 63 | 1 |
| Tree | Intact | 331 | 76 | 65 | 0 | 62 | 0 |
| Tree | Resume | 274 | 60 | 28 | 7 | 19 | 0 |

At 4K Dense Resume gained 32 [23, 42] interrupted wins against
Intact and lost 34 [23, 46] intact. Tree Resume gained 7 [3, 12]
and lost 37 [26, 49]. Paired 95% percentile intervals over 5,000
story draws, seed 4352. These intervals are conditional on one
training stream and the same open stories used in earlier tests.

## What did the tree find?

| Correct group opened /256 | Lead 4K | Gap 4K | Lead 16K | Gap 16K |
|---|---:|---:|---:|---:|
| Start | 229 | 6 | 230 | 4 |
| Intact | 228 | 2 | 225 | 0 |
| Resume | 232 | 45 | 230 | 4 |

Count any head in any layer at the final query. In 96 interrupted
4K pairs the trained tree missed both openings and solved none.
Among 19 pairs with one opening it solved three, among 13 with
two openings it solved four. Intact 4K access stayed high while
recall fell. Reaching a group does not guarantee the reader will
use it. The last query is only one path for information.

## Ordinary language cost

Mean bits per ID on 65,536 report targets and the final quarter
of each 4K window. Lower is better.

| Reader | Practice | 1K | 4K | Last quarter | Training s |
|---|---|---:|---:|---:|---:|
| Dense | Start | 2.08983 | 2.05145 | 2.03152 | — |
| Dense | Intact | 2.11147 | 2.07376 | 2.05498 | 406 |
| Dense | Resume | 2.14449 | 2.10983 | 2.09321 | 390 |
| Tree | Start | 2.12868 | 2.11559 | 2.09278 | — |
| Tree | Intact | 2.15259 | 2.13342 | 2.10555 | 1,040 |
| Tree | Resume | 2.17929 | 2.16729 | 2.14916 | 1,172 |

Both Resume arms exceeded the .03-bit allowance against Intact
and Start and fell below both 90% recall guards. Neither reached
20 interrupted 16K wins. Times exclude validation and saving on
a shared RTX 3090. [F454](../00454-recsa-varied/README.md)
mixes the two layouts. [F461](../00461-recsa-address/README.md)
separately tests training signals for the branch choice.

## Reproduction

Use [Makefile](Makefile), the prepared F146 cache, F435 and F441
inputs, GPU 0 and a new OUT. Run `make test preflight`, inspect the
checks, then `make run verify`. Rows, target alignment, first
updates, prefix isolation and initial validation passed. Fresh
process replay checked validation at every saved step and recovered
the terminal arrays exactly. The CPU audit checked the schedules,
scores, openings, paired intervals and decisions. Both development
suites passed. Atomic sums can vary between training runs.
Logs and models are under
`~/data/research/llm-fundamentals/exp_00446/001_resume/`.
