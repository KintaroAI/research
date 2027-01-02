# F648 · Varying color helped transfer, with a cost on red

[Plan](../tasks/00636-e5-colors.md) · [Explore both trajectories](/home/user/data/research/llm-fundamentals/exp_00648/001_colors/index.html) · [Campaign](../../MEMORY_SIX_HOURS.md)

At 1,024 updates the four-slot interface got **153/256 answers** on
four unused colors, against 99 for [red-only training](../00646-e5-acquire/README.md).
It solved five complete panels against zero. On red it fell from
60/64 to 48/64. The final checkpoint cleared all criteria. The
predeclared two-checkpoint test failed at 768.

## What changed

Take “Sam gave the red box to Amy.” A panel requires correct answers
about who owned the box before and after, with both actor orders and
both giving and receiving. One error loses the whole panel. The question
comes after the four continuous vectors. Frozen Qwen2.5-3B-Instruct
can return any token. A tied first choice counts as wrong.

Use the same eight name pairs, roles, update count, projection seed,
KL objective and [cached text teacher](../00643-e5-continue/README.md)
as F646. Each update has 32 requests. Red repeats the same 64 requests
512 times. Varied sees 256 requests 128 times each across red, blue,
green and yellow. White, black, orange and pink appear in neither
training schedule. The normalization statistics come from the broader
training bank and can reflect the unused colors. This checks sensitivity
to color inside the training data, with familiar people and questions.

| Updates | Red answers on red /64 | Varied on red /64 | Red on unused /256 | Varied on unused /256 | Red unused panels /32 | Varied unused panels /32 |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 128 | 34 | 27 | 91 | 74 | 0 | 0 |
| 256 | 34 | 19 | 63 | 73 | 0 | 0 |
| 512 | 46 | 31 | 95 | 127 | 1 | 0 |
| 768 | 47 | 38 | 83 | 132 | 0 | 2 |
| 1,024 | 60 | 48 | 99 | 153 | 0 | 5 |

## How much did it generalize?

At 768 both unused panels involved Tim and Rose. The minimum was four
net gains, spread over at least three pairs and two colors. Red also
missed the 48-answer floor and one verb by role cell scored 8/16
against a minimum of nine. At 1,024 all four red cells scored 12/16.
On the four training colors combined Varied got 197/256 and 15/32 panels.

| At 1,024 | White | Black | Orange | Pink |
|---|---:|---:|---:|---:|
| Red answers /64 | 29 | 28 | 22 | 20 |
| Varied answers /64 | 45 | 36 | 41 | 31 |
| Varied panels /8 | 3 | 1 | 1 | 0 |

Sam and Amy solved white and orange. Tim and Rose kept white but lost
orange. Jane and Max solved white and black. The five final successes
therefore include just one of the earlier two. On the unused colors the
reader solved both roles together 45/128 times and both orders together
34/128 times. Nine ties counted as errors. Collapsing order solved zero
panels throughout. One seed and a late improvement warrant checking
whether the same panels persist before widening the task. There is
no evidence here on new names, retrieval or general language.

## Verification and reproduction

All ten admission checks passed, including the original 512 decisions
at initialization and at the end of red training, direct teacher logits,
reversed addresses and the [schedule](../dev/e5_memory/colors.py).
The [audit](../dev/e5_memory/colors_audit.py) reconstructed the requests,
recounted 3,072 decisions per arm and checked the initial and final
weight hashes. Reloading the final weights reproduced all 512 decisions.
The saved student top two do not independently reconstruct full KL.
The interactive comparison matched the audit in 100 desktop and mobile views.
No evaluation questions were used. The closed exam stayed sealed.

One RTX 3090, 851,968 student positions, 305 seconds of optimization
and 9.40 GB peak allocation. Admission, teacher preparation, scoring
and replay cost extra. Use the pinned F627, F630, F643 and F646
[artifacts](/home/user/data/research/llm-fundamentals/) and the
same Qwen revision as F646.

```sh
cd llm-fundamentals/00648-e5-colors
out=$(mktemp -d)
make setup check OUT="$out"
make train replay audit page OUT="$out"
```
