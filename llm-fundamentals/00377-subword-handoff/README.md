# F377 · The address followed the order of names through a reversal

**Negative.** With both names in the same positions, the frozen
[F375](../00375-subword-actors/README.md) address got **768/768**
when the same person should appear first and **0/768** when preserving
the event required reversing the mentions. All 1,792 messages decoded
exactly, including every name, object and relation. The comparison
lost direction even though the child retained the text.

### An actual query

“Jack gave a ball to Bob today.” Which second sentence describes
the same transfer? Both options in each row use the same words.
The table shows the winner by number.

| Option 1 | Option 2 | Correct | F375 | F258 |
|---|---|---:|---:|---:|
| Jack gave the ball to Bob today. | Bob gave the ball to Jack today. | 1 | 1 | 2 |
| Jack received the ball from Bob today. | Bob received the ball from Jack today. | 2 | 1 | 2 |
| Today Jack received the ball from Bob. | Today Bob received the ball from Jack. | 2 | 1 | 2 |

The last two rows show how an ordinary language model could
occasionally pick the right person. Reversing the people in the
query tests whether its preference tracks who gave the ball.

## The two changes have different effects

Independently change verb direction and move “today” between the
start and end, shifting **both** names. The figures below count
correct choices out of 768 per column. “Inverse” means preserving
the source and recipient requires reversing their order of mention.
Changed positions move each name one slot within the eight-ID text.

| Method | Same, fixed | Same, moved | Inverse, fixed | Inverse, moved |
|---|---:|---:|---:|---:|
| Matched address | 768 | 532 | 0 | 247 |
| Initial address | 768 | 446 | 2 | 323 |
| Displaced training | 768 | 476 | 25 | 314 |
| Raw child message | 768 | 499 | 0 | 289 |
| Frozen content key | 768 | 656 | 2 | 129 |
| F258 language model | 689 | 681 | 195 | 194 |
| First ID | 576 | 384 | 192 | 384 |
| First name | 768 | 768 | 0 | 0 |
| Token counts | 384 | 384 | 384 | 384 |
| Scripted role from decoded text | 768 | 768 | 768 | 768 |

The Matched address reached 84.64% on same-form and 16.08% on inverse
trials, 50.36% overall. Moving the names increased the inverse score.
But **zero of 768 inverse query pairs** got both decisions right when
we switched who gave the object. This is consistent with weakening a
position cue. First ID alone tied whenever “Today” started either
text. First name always copied mention order even after a shift.

| Method | One person /256 | Same form /1,536 | Inverse /1,536 | Inverse strict pairs /768 |
|---|---:|---:|---:|---:|
| Matched address | 216 | 1,300 | 247 | 0 |
| Initial address | 206 | 1,214 | 325 | 4 |
| Displaced training | 215 | 1,244 | 339 | 10 |
| Raw child message | 228 | 1,267 | 289 | 0 |
| Frozen content key | 253 | 1,424 | 131 | 0 |
| F258 language model | 207 | 1,370 | 389 | 30 |
| First ID | 160 | 960 | 576 | 0 |
| First name | 256 | 1,536 | 0 | 0 |
| Token counts | 256 | 768 | 768 | 0 |
| Scripted role | 256 | 1,536 | 1,536 | 768 |

With one person (“Jack carried a ball to school today.”), Matched
reached 128/128 with the name in the same slot but only 88/128 when
it changed. The fixed shift in F375 moved both names together.
Testing the positions independently revealed the failure.

## Different verbs

Each cell counts hits out of 512. No relation cleared the 55% inverse
requirement for Matched. Its one-person score of 84.38% missed 90%.
The direction and direction-by-position checks also failed on
inverse statements.

| Verb pair | Matched same | Matched inverse | F258 same | F258 inverse |
|---|---:|---:|---:|---:|
| gave / received | 439 | 78 | 438 | 163 |
| sold / bought | 434 | 76 | 476 | 139 |
| lent / borrowed | 427 | 93 | 456 | 87 |

## The ordinary language model

The frozen [F258](../00258-subword-dense/README.md) reader chose
the less surprising continuation after the query and the fixed
phrase “In other words,”. It summed negative log probabilities
over all eight candidate IDs. It passed the one-person opportunity
check with 207/256, at least 78.13% in each placement, and 79/128
strict paired wins. A strict win requires choosing correctly after
both versions of the query, keeping both alternatives fixed.

F258 reached 57.26% overall on two-person trials, 89.19% same-form
and 25.33% inverse. It tracked both queries correctly in 602/768
same-form pairs and only 30/768 inverse pairs. The language model
was less sensitive to position. The fixed prompt and likelihood
can reflect narrative preferences. These numbers apply to this
small reader and prompt.

## Scope and verification

The [registered test](../tasks/00365-subword-handoff.md) used
eight name pairs and four nouns, both orders of each name pair,
both forms and both placements in the query and alternatives.
The query used “a”, both alternatives used “the”. These authored
examples are repeated, dependent, open tests. Of 33 IDs in the
two-person material, nine occurred in the artificial F375 fit.
No actor IDs occurred in that fit. The frozen writer already
knew the vocabulary. Every child decoded exactly. All 32
one-person and 96 two-person blocks qualified.

The 32-value Matched address learned a synthetic first-symbol
match. Initial kept its starting weights, Displaced learned shifted
pairs. Raw and Content use the 512-value child and 128-value
duplicate-child key. Each scores by cosine. Ties receive half.
The scripted control selects the first name with “to” and the
second with “from” on decoded text. It solves this limited
grammar. Testing general role transfer requires a form in which the
preposition can stay fixed while the roles change.

Source `ea51c1a0`. Use the [Makefile](Makefile), the F375 archive,
F258 weights and their dependencies. The new runner's numeric suffix
keeps it separate from F285. Seven tests passed after correcting
the out-of-range damaged-ID sentinel in a test fixture. Setup
reproduced F375, checked order invariance, and compared causal
likelihoods with separately truncated prompts. The 3090 handled
frozen message inference, F258 used CPU FP32 with FP64 loss sums.
Replay matched all saved arrays and the score JSON exactly. An
independent CPU audit checked rendered roles, saved projections,
matching, eligibility and full-prompt causal likelihoods. Peak GPU
memory reserved was 404,750,336 bytes. No training or closed data.
Artifacts live under `~/data/research/llm-fundamentals/exp_00377/`.

```sh
export OUT=$(mktemp -d)
make test preflight
# Inspect setup.json and record admission before scoring.
make run verify
cmp "$OUT/scores.json" "$OUT/verified.json"
```
