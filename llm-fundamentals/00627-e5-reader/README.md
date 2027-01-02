# F627 · Frozen Qwen reads a transfer from one E5 vector

[Plan](../tasks/00615-e5-reader.md) · [Results and checkpoint](/home/user/data/research/llm-fundamentals/exp_00627/001_reader/) · [Campaign](../../MEMORY_SIX_HOURS.md)

**Ownership passed. The combined city question failed on original text.**
Reading a learned continuous reconstruction of the event, Qwen got
1,014 of 1,024 owner questions right. Original text gave 1,015.
In the pilot with a new city mapping, even original text gave only
382 of 512, with zero complete panels. We stopped that task before
testing the adapter. Its ability to combine new facts remains open.

## What the record contains

In [F602](../00602-memory-transfer-roles/README.md) we specified
ownership questions when writing the memory. Here the writer sees
one ordinary sentence, such as “John received the green box from Bob.”
Frozen E5-base-v2 writes 768 float32 values. An event address is supplied.
Only later do we ask who had the box before or after the transfer.

[The adapter](../dev/e5_memory/read_fit.py) learns from 2,688 distinct
sentences, crossing 84 training name pairs, two orders, two verbs and
eight colors. It sees neither a question nor an answer. It learns
five Qwen input embeddings in an eight-position event including the
newline. Three fixed IDs from the training template provide the
remaining positions. It reconstructs the names, verb, color and
preposition as continuous vectors. A single frozen Qwen2.5-3B-Instruct
context receives those eight positions and the later question.
The readout takes the best unrestricted next token. Exact ties fail.

The [test schedule](../dev/e5_memory/read_cases.py) uses the known
words and new name pairs of F602. No pair crosses splits. An owner
panel requires all eight decisions across verb, actor order and time.
Reversing actors preserves the bag of words. Reversing verb and
preposition also changes the answer. Neither the role nor the verb
can be ignored by a successful system.

## First check the reader

| Pilot | Original | Empty | Reversed against original truth | Both actor orders right | Full panels |
|---|---:|---:|---:|---:|---:|
| Owner | 128/128 | 0 | 0 | 64/64 | 16/16 |
| City | 382/512 | 256 | 120 | 126/256 | 0/16 |

The city task appends two later visits to different cities and asks
which city the specified owner visited. Each panel also crosses
mapping and display order, giving 32 variants. Original performance
missed the 85% row floor, four required panels and 70% reversal floor.
The failure already exists with perfect event access. No city
training, prompt search or main city test followed within F627.

All 18 setup checks passed, including correct exclusion of this task.
The [preflight](../dev/e5_memory/read_gate.py) checked the complete
token sequence and logit equality between text IDs and the actual
embedding path. Training, pilot and test held 2,688, 60 and 384
unique records. The minimum distance under actor reversal in the
test archive was .0412 on unit vectors. The grammar control matched
all gold answers. Altering coordinates, omitting rows or accepting
tied outputs failed the fixtures.

## Held-out ownership

| Method | Rows / 1,024 | Before / after | Gave / received | Reversal pairs / 512 | All eight / 128 |
|---|---:|---:|---:|---:|---:|
| Original text | 1,015 | 512 / 503 | 512 / 503 | 503 | 119 |
| Continuous reconstruction | **1,014** | 512 / 502 | 512 / 502 | 502 | **118** |
| Nearest training token per slot | 1,015 | 512 / 503 | 512 / 503 | 503 | 119 |
| No record | 0 | 0 / 0 | 0 / 0 | 0 | 0 |
| Original, actors reversed | 7 | 0 / 7 | 0 / 7 | 0 | 0 |
| Recalled, actors reversed | 10 | 0 / 10 | 0 / 10 | 0 | 0 |
| Keep first actor order | 512 | 256 / 256 | 256 / 256 | 0 | 0 |
| Unrelated pair | 0 | 0 / 0 | 0 / 0 | 0 | 0 |
| One constant event | 64 | 42 / 22 | 32 / 32 | 0 | 0 |

Soft recall cleared the 70% row floor, retained 118 of 119 original
panels and added none. Both controls specified for the paired test
solved zero panels. Resampling 24 unordered name pairs 20,000 times,
seed 627, gives a 95% interval of +79.23 to +100 percentage points
over each control. Against original text the interval was −2.50 to
0.00. No equivalence claim. Removing repeated questions leaves 761
of 768 for continuous recall and 762 for text. Counting distinct
panels gives 89/96 and 90/96 respectively.

All ten continuous errors were after a received transfer. The one
additional failure relative to text was “Sam received the yellow
box from Ben.” The model said Ben after the transfer. Under nearest
cosine lookup restricted to training tokens at each position, all
five slots matched on all 384 distinct held-out events. The Qwen
readout could still err even with exact token recovery. Mean input
embedding cosines across the five positions were .9874, .9999,
.9990, .9999 and .9894.

## Cost and interpretation

The 768→256→10,240 adapter used 2,828,544 trainable parameters with
GELU. Per-feature E5 statistics come from training only. Train on
mean squared error divided by mean squared target magnitude.
One RTX 3090, seed 627, AdamW .001 decaying to .0001, weight decay
.01, clip 1, 4,096 steps with 128 random examples each. Final
normalized training error .000611. Fitting took 7.87 s and peak
allocation 570 MB. Qwen stayed in BF16 with both models frozen.
PyTorch 2.10.0+cu128, Transformers 5.2.0.

Writing the three sets from cached weights took .94 s, 37,584 E5
input positions. Reconstructing the 384 test events took .139 s
including first use. Asking 1,024 questions took 4.13 s for Soft.
Each prompt uses 32 positions, the same as text. The original
measurement of 8.40 s includes two forwards for logit equality.
Peak test allocation was 6.69 GB. The interface needs 11,320,320
bytes including normalization. Each record needs 3,072 bytes
against 32 bytes for eight int32 IDs. For these short events this
is an expensive way to preserve syntax.

The answer depends on the recalled vector. These results establish
a supervised transcription path with a known template, familiar words
and a supplied address. They leave shorter opaque prompts, new grammar,
automatic retrieval, storage savings and long-term stability unresolved.
Next test a generated intermediate owner before adding a city query.
Check the intermediate answer by deliberately swapping it.

## Verification

[Reader](../dev/e5_memory/read_path.py) · [Evaluation](../dev/e5_memory/read_eval.py) · [Scoring](../dev/e5_memory/read_scores.py) · [Independent audit](../dev/e5_memory/read_audit.py)

Training at `b48632b4`, evaluation `7061604f`, CPU audit `0d78f5ed`.
Integrated tag `exp/00627`, 1 January 2027. The CPU audit reconstructed
the schedule, source addresses, answers, qualification, gains and
losses. The GPU reload checked the two highest scores and IDs on
every test prompt plus all resampled intervals. No closed exam.

With the [F590](../00590-memory-reader/README.md) Qwen weights and
[F612](../00612-e5-retrieval/README.md) E5 weights on local disk

```sh
make -C llm-fundamentals/00627-e5-reader all OUT="$(mktemp -d)" \
    E5=/tmp/e5ref/model QWEN=/tmp/frozen590/Qwen2.5-3B-Instruct
```
