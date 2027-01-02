# F664 · Rotating practice partners helps identify people but leaves the roles confused

[Plan](../tasks/00652-e5-partners.md) · [Data](/home/user/data/research/llm-fundamentals/exp_00664/001_partners/) · [Campaign](../../MEMORY_SIX_HOURS.md)

**Negative.** On 21 excluded pairs in four unused colors, rotating
partners raised correct answers from 150 to 296 of 672. Responses
naming an absent prior partner fell from 109 to one. Yet the reader
gave the other actor's name 298 times, and repeating the answer to
the first question scored just as well. Only four of 336 transfers
had both roles right. Even the original eight pairs lost all their
complete panels.

This misses the predeclared majority and four-panel thresholds.
The intervention improved the choice of people. We have no evidence
it taught the frozen reader to reliably distinguish who gave the box
from who received it through the four continuous slots.

## Matched comparison

[F660](../00660-e5-held/README.md) found no complete new-pair transfer
when each person always practiced with the same partners. Freeze the
[F648](../00648-e5-colors/README.md) start, frozen E5 and Qwen models,
four slots, 1,024 updates, loss, AdamW settings and 32 requests per
update. In both runs use red, blue, green and yellow for teaching and
white, black, orange and pink as the unused colors. Keep the event
address supplied.

A cycle contains eight updates. Keep each person's frequency at every
update. Within each cycle also preserve their exposure by color, verb,
question and displayed position. Out of 1,527 possible eight-pair
graphs with the original participant counts, use the original eight
in cycle one and then prioritize uncovered pairings. All 45 eligible
pairs appear by update 104. Individual pair exposures range from one
to 77 cycles, versus 128 for the eight original pairs in the baseline.
This intervention changes the distribution and spacing of pair
practice while holding individual exposure constant.

## Answers and complete panels

Each cell gives correct answers and complete panels. A panel requires
all eight answers over both name orders, verbs and questions. Ties fail.
Nearest copies both answers from one practiced event using the new
schedule's training bank. Pairs outside normalization are the primary
transfer test. For those, copying one practiced pair can never recover
both people.

| Pairs | Colors | Possible | Fixed partners | Rotating partners | Nearest | Text |
|---|---|---:|---:|---:|---:|---:|
| Original 8 | Teaching | 256 / 32 | 197 / 15 | 126 / 0 | 256 / 32 | 256 / 32 |
| Original 8 | Unused | 256 / 32 | 153 / 5 | 126 / 0 | 236 / 24 | 256 / 32 |
| Extra 37 | Teaching | 1,184 / 148 | 265 / 0 | 543 / 0 | 1,184 / 148 | 1,184 / 148 |
| Extra 37 | Unused | 1,184 / 148 | 260 / 0 | 568 / 0 | 1,116 / 116 | 1,184 / 148 |
| Excluded 21 | Teaching | 672 / 84 | 143 / 0 | 290 / 0 | 251 / 0 | 672 / 84 |
| Excluded 21 | Unused | 672 / 84 | 150 / 0 | 296 / 0 | 240 / 0 | 672 / 84 |

## Primary errors

| Method | Correct | Other actor | Prior partner | Other response | Ties | Both roles /336 |
|---|---:|---:|---:|---:|---:|---:|
| Fixed partners | 150 | 150 | 109 | 238 | 25 | 1 |
| Rotating partners | 296 | 298 | 1 | 63 | 14 | 4 |
| Repeat first order | 291 | 291 | 2 | 76 | 12 | 8 |
| Repeat first question | 296 | 296 | 0 | 68 | 12 | 0 |
| Reverse transfer | 298 | 296 | 1 | 63 | 14 | 5 |

Prior partner means one of the original eight pairings in both
conditions, excluding either actor present in the event. The full
audit includes per-person scores and exact counts by exposure.

| Unused color | Fixed answers /168 | Rotating answers /168 | Rotating panels /21 |
|---|---:|---:|---:|
| white | 38 | 70 | 0 |
| black | 33 | 73 | 0 |
| orange | 33 | 79 | 0 |
| pink | 46 | 74 | 0 |

## Verification and limits

The gate checked all 2,880 teacher responses on eligible pairs,
replayed the earlier start and endpoint, and matched both highest
IDs and logits on the 4,224 F660 requests. A disposable first update
reproduced gradient norm 136.07785 and matched the first trained state.
The final projection was reloaded for another full test. Independent
audit checked pair scheduling, exposure, the 21 exclusions, controls,
and archived answers. A second recount from saved logits confirmed
the headline counts.

The training budget was 32,768 requests and 851,968 positions per
condition. Actual optimization took 305.2 seconds on one RTX 3090.
Admission took 36.8 seconds. The new run including its first
evaluation took 324.5 seconds and peak allocation was
9.40 GB. These costs exclude the separate replay.
One seed, a fixed synthetic grammar and a supplied address limit
conclusions. The 21 excluded pairs are outside both normalization and
projection practice. Some events were probed in earlier open tests.
The 37 extra pairs were used in normalization and now also receive
updates. Do not count their gain as transfer to unpracticed pairs.

Run here with the [original assets](Makefile) and an empty destination.

```sh
make setup check OUT=/tmp/partners-new
make train replay audit OUT=/tmp/partners-new
```
