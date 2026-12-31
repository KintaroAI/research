# F594 · Which teaching signal preserved the roles?

**Negative on spontaneous role learning.** [Plan](../tasks/00582-memory-objective.md)
· [Checks](../tasks/00582-memory-objective.json) · [Selector](../dev/memory_pool.py)
· [Training](../dev/memory_objective.py) · [Evaluation](../dev/memory_objective_eval.py)
· [Independent recount](../dev/memory_objective_audit.py)
· [Inspect all 25 conditions](/home/user/data/research/2026-12-31-frozen/index.html)
· [Saved evidence](/home/user/data/research/llm-fundamentals/exp_00594/001_objective/)
· [Replay](/home/user/data/research/llm-fundamentals/exp_00594/001_objective/verify.log)

Teaching the word roles solved 88/128 scenes with changed verbs. Answer labels and teacher probabilities each solved zero.
The supervised selectors carried the associations across all the
tested wordings. The reader still struggled with the inverse question.

## What was learned

Replace the F592 adapter and tree writer with two shared attention scores
over individual words in each sentence. Use one 262,530-parameter MLP.
There is no sequence position in the scorer. Each sentence yields two
continuous weighted means of Qwen embeddings. Store the four vectors
per record, then add fixed colons and periods on read. Both records
are encoded before the question and independently of each other.

Teacher tries to match the frozen reader's next-token distribution
on original English. Its top 32 tokens retained mean mass 1.000000
at the recorded precision. Label sees the correct owner's name
as the answer. Lexical sees which word embedding each slot should
produce, with no answer questions during training. Same initialization,
sampling and training cases. The source words, number of slots per
clause, sentence boundaries and punctuation are supplied, even in
the first two arms. None of these fits updates the 3B reader.

## Changing records and questions

Each cell is **correct rows / complete scenes** out of 1,024 and 128.
All eight answers must track both flips. The two choices are only used
in scoring. The main observations use soft vectors at the last step.
Training used only original inverse wording and forward questions.

| Prompt | English | Teacher | Label | Lexical | Lexical highest word |
|---|---:|---:|---:|---:|---:|
| Original | 961 / 88 | 500 / 0 | 534 / 0 | 945 / 87 | 945 / 87 |
| Changed verbs | 927 / 84 | 503 / 0 | 532 / 0 | 946 / 88 | 945 / 87 |
| Direct syntax | 824 / 65 | 498 / 0 | 509 / 0 | 946 / 88 | 945 / 87 |
| Reverse question | 963 / 94 | 511 / 0 | 510 / 0 | 763 / 24 | 763 / 24 |
| New draw and verbs, diagnostic | 895 / 59 | 502 / 0 | 521 / 0 | 929 / 84 | 926 / 85 |

Lexical got 26/62 opposite-order scenes in the original, 27/62
with new verbs or direct syntax, and only 2/62 in reverse. The
unrestricted top token was correct 945, 946, 946 and 692 times
respectively. Fixing either assignment with changed verbs gave
511 rows and zero scenes. The gain over either was 68.75 percentage
points in full scenes, paired 95% bootstrap interval 60.16 to 76.56.
The two answer-trained systems had zero gain on this measure.
Forcing their highest word also gave zero scenes everywhere.

The diagnostic used “sits in” and “went to” on a different draw
from the same held-out vocabulary partition. Its 217/256 English
pilot missed 85% by one row, so treat it as descriptive. A pilot
option mismatch on this new seed was caught before fitting. Its
answer choices now come from its own panel, and the matching pilot
was rerun. The original pilot scored 245/256 and 27/32 with exact
compact embeddings across all three fits.

## What went wrong

For “The pen is in the pink box.” the two slots with teacher
supervision selected “the” and “The”. In the same scene the
supervised control selected “pink” and “pen”. On the original
test the teacher selected the intended role 0%, 0%, 0%, 66.0% of
the time in A1, A2, B1, B2. Label got 0%, 16.8%, 0%, 11.3%.
The lexical objective produced 100% for each on every wording.
High attention confidence can accompany a useless selection.

| Pilot at updates | 0 | 64 | 256 | 512 | 1,024 | 2,048 |
|---|---:|---:|---:|---:|---:|---:|
| Teacher, rows of 256 | 128 | 121 | 119 | 131 | 125 | stopped |
| Label | 128 | 147 | 144 | 171 | 173 | 127 |
| Lexical | 128 | 245 | 245 | 245 | 245 | 245 |

Teacher hit the predeclared stop. Label temporarily developed the
opposite convention. At step 1,024 its maxima matched reversed roles
76.6%, 78.9%, 85.9%, 73.4% of the time. It solved six pilot scenes.
By the endpoint the first figure was 4.7%. This suggests a fragile
optimization path. One start cannot identify a general cause.

**Search.** Best alignment and the elementwise product of paired
vectors each solved 124/124 object and 122/122 owner comparisons
in *every* condition with lexical supervision, including reversed
order with changed verbs. Fixed order scored zero on pure reordering.
Best alignment there gave 0 and 0 pairs for Teacher and 47 and
98 for Label. Two supplied alternatives with the same vocabulary
are a local test. This gives no cost or recall estimate for an index.

## Cost and reproduction

Seed 594, 4,096 open training scenes, batches of 32, AdamW .001,
clip 1. No closed exam. Fits on the 4090 took 164.1 s for Teacher
plus 99.4 s to prepare, and 8.7 s plus 2.1 s for Lexical. Label
took 679.6 s plus 1.0 s on the 3090. Peak allocations were 10.36,
8.46 and 10.35 GB. The common 4090 scoring pass took 116.5 s.
The reader sees 37 positions, the same as compact text. Four BF16
vectors occupy 16,384 bytes per record. Four 32-bit word indices
occupy 16 bytes and need the same punctuation convention.

Use the [F590 environment](../00590-memory-reader/README.md#reproduction)
and F593 reference rows. The other archived results are needed only for
the viewer. Training code at `b54cbf4a`, scoring at `5b9de203`,
complete reproduction at `exp/00594`. All 25,600 viewer cases were
checked against the saved scores in Chromium, including reverse answers,
attention weights and mobile layout. The replay compares all saved
test records, summaries, attention and search evidence exactly. A
separate CPU recount checks both panels and paired point estimates.

```sh
export OUT=$(mktemp -d)
make test
CUDA_VISIBLE_DEVICES=0 make pilot ARM=label
make pilot ARM=teacher
make pilot ARM=lexical
make combine
CUDA_VISIBLE_DEVICES=0 make train ARM=label
make train ARM=teacher
make train ARM=lexical
make score verify audit
# With all five canonical result directories in DATA
make page
```
