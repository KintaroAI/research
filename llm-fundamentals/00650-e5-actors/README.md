# F650 · Restoring two names reproduced every ownership answer from text

[Plan](../tasks/00638-e5-actors.md) · [Interventions and responses](/home/user/data/research/llm-fundamentals/exp_00650/001_actors/) · [Campaign](../../MEMORY_SIX_HOURS.md)

**The diagnostic passed.** On new names with old verbs, replacing just
the two names in [F647](../00647-e5-certify/README.md) raised complete
ownership panels from **11 to 119 of 128**. Fixing the action words
alone left the score at 11. Across all four conditions the name repair
gave the same choices as reading the original text on **4,096/4,096**
requests. This includes the reader's mistakes. The repair is an
oracle that uses the original event. A working readout would have to
recover the names from the stored vector.

## What the intervention changes

The frozen projection transcribes a supplied E5 vector into a short
sentence, such as “Mary gave the green box to Eric.” Replace only the
specified positions in the resulting eight-token row. Use the same
row for both ownership questions. The [bank builder](../dev/e5_memory/actors_cases.py)
never sees a question, answer or reader prediction. We froze all 48
banks before testing any new answers with Qwen2.5-3B-Instruct.

A panel covers both orders of the same two people, both verbs and both
questions. Only eight correct untied answers solve it. Entries below
are complete panels out of 128. The four groups combine an original
and a later cast with giving or receiving verbs learned in each phase.
Both vocabulary sets were familiar before this diagnostic.

| Repair | Original | New names, old verbs | Old names, new verbs | New |
|---|---:|---:|---:|---:|
| None | 119 | 11 | 99 | 84 |
| First name | 119 | 67 | 112 | 111 |
| Second name | 119 | 15 | 103 | 86 |
| Both names | 119 | 119 | 127 | 120 |
| Verb, preposition, or both | 119 | 11 | 99 | 84 |
| Names and action words | 119 | 119 | 127 | 120 |
| Original text | 119 | 119 | 127 | 120 |
| Reverse, unrelated actors, or flipped direction | 0 | 0 | 0 | 0 |

The primary condition gained 108 panels and lost zero relative to
either the original projection or repaired action words. The gain was
84.38 percentage points (paired 95% interval +72.11 to +93.98). It
also beat all three damaged banks. We used 20,000 paired draws over
24 original name pairs, seed 641. The 128 scheduled panels include
96 unique panels. The improvement on unique panels was 10 to 90.
Old names with new verbs and New cleared the same descriptive tests.
Original had no incorrect actors and no gain, so it failed a strict
improvement rule. These are repeated open comparisons without
adjustment for exploratory contrasts.

## Why the first name mattered more in total

For new names with old verbs, the first name was wrong in 162 of
384 events and the second in 49. Correcting the first name alone
fixed many more answers in total because it had more opportunities.
Where only one name was wrong, fixing that name recovered nearly
everything for either position.

| Originally wrong | Events | Requests | No repair | First | Second | Both |
|---|---:|---:|---:|---:|---:|---:|
| Neither | 215 | 564 | 558 | 558 | 558 | 558 |
| First only | 120 | 330 | 165 | 329 | 165 | 329 |
| Second only | 7 | 14 | 7 | 7 | 14 | 14 |
| Both | 42 | 116 | 0 | 57 | 58 | 114 |
| All | 384 | 1,024 | 730 | 951 | 795 | 1,015 |

On the 460 affected questions, answers improved from 92 to 239 of
240 in one order and 80 to 218 of 220 in the other. The final repair
solved 503/512 role pairs and 503/512 reversal pairs, with one tie.
It removed all 32 colliding pairs of transcribed sentences while
leaving 180 verb changes in place. Of those changes 179 replaced
“gave” with “handed”. One replaced “received” with “handed” but
still had “from”. Prepositions were always correct. This test cannot
isolate the relative importance of the verb and the preposition in
arbitrary language. [Choice verification](verify_choices.py) found
no winner changes after restoring the action words alone, including
on other conditions. We did not require identical logits between
differently worded prompts.

## Checks and limits

Reversing true names in their proper token positions or flipping
the verb and preposition with correct names made the reader select
the opposite owner 1,015/1,024 times each on the primary group.
Using a disjoint pair with the same verb gave zero correct answers.
Ignoring order or using unrelated addresses on the repaired bank
also yielded zero complete panels.

All 17 admission checks passed. We reproduced the original top two
and scores on text, projected and displaced names for every condition,
including displaced-address controls. The [independent audit](../dev/e5_memory/actors_audit.py)
rebuilt the banks, schedules and comparisons. It checked saved logits
for repeated prompts and recounted all outcomes. The main run covered
49,152 direct answers in 201.6 seconds of reader inference on one RTX
3090, with 6.61 GB peak allocation. Setup, preflight and verification
cost extra. No fitting, new questions or closed exam access.

The goal here was to find a useful intervention target. Exact names
with a supplied event address are unusually informative. This cannot
show that the original E5 vector still preserves them or that a reader
can learn the repair without ground truth. Next test a direct path
from that vector to the two actor positions, retaining F637's old-output
penalty and holding the six surrounding tokens fixed.

## Reproduce

Use the frozen Qwen revision from F647 with the F627, F636 and F647
outputs. [Reader and scoring](../dev/e5_memory/actors_run.py) use the
original batch size and question order.

```sh
cd llm-fundamentals/00650-e5-actors
out=$(mktemp -d)
make setup check OUT="$out"
make run audit OUT="$out"
```
