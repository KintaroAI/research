# F590 · Can a frozen reader follow two independent changes?

**Complete · Inverse wording qualified. Direct wording missed.**
[Plan](../tasks/00578-memory-reader.md) · [Checks](../tasks/00578-memory-reader.json)
· [Reader](../dev/memory_reader.py) · [Events](../dev/memory_boxes.py)
· [Metrics](../dev/memory_metrics.py) · [Independent recount](../dev/memory_audit.py)
· [Scores](/home/user/data/research/llm-fundamentals/exp_00590/001_reader/results.json)
· [Replay](/home/user/data/research/llm-fundamentals/exp_00590/001_reader/verify.log)
· Reader revision `db36fdc2` · Tag `exp/00590`

**Frozen Qwen2.5-3B-Instruct got all eight answers in 88/128
scenes with inverse wording and 65/128 with direct wording.**
Erasing either record yielded zero perfect scenes. Compact text
scored 87/128 at 37 positions versus 51 for inverse English.
Use inverse English as the primary baseline for F314 messages.

## One context and two independent records

For example, “The key is in the red box. The coin is in the blue
box.” The second record says “The blue box is with Alice. The red
box is with Tom.” Ask who has the key. Ask about the coin separately.
Swap the objects, swap the people, then do both. Each answer must
change when either record flips. Each prompt is a fresh call with
both records and a single question. The names are options only in
the scorer. A tie misses. A partial reader can hit at most half
the rows and zero four-way tests. Count all rows including ties.

| Source | Correct / 1,024 | Four / 256 | Eight / 128 | 95% for eight | Unrestricted first name / 1,024 |
|---|---:|---:|---:|---:|---:|
| Direct English | 824 | 136 | 65 | 42.2–59.3% | 826 |
| Inverse English | 961 | 201 | 88 | 60.3–76.1% | 962 |
| Compact lists | 945 | 197 | 87 | 59.5–75.4% | 945 |
| No object record, inverse | 506 | 0 | 0 | 0–2.9% | 418 |
| No owner record, inverse | 508 | 0 | 0 | 0–2.9% | 0 |

Direct English uses “The red box holds the key” and “Tom has the
red box”. Compact lists render both records as color and value,
such as “red: key. blue: coin.” Both English versions use identical
underlying scenes. The compact prompts are identical across versions.
Inverse beat compact by 0.8 percentage points on complete scenes
(paired scene bootstrap 95% interval −8.6 to +10.2). The difference
for direct was −17.2 [−25.8, −9.4]. Intervals describe the open
scene sample, with repeated names and colors, on a single model.
The unrestricted first token can win a BF16 tie in the two-way test.

**Exploratory order check.** When the box colors occur in the same
order in both records, direct English solves 64/66 scenes. Opposite
order reduces that to 1/62. Inverse English gives 62/66 and 26/62.
Compact gives 61/66 and 26/62. A strategy that ignores colors and
matches positions can pass all eight questions on aligned scenes.
Require results on the opposite order in future work. There is no
evidence yet about compressed vectors, long histories or open answers.

## Setup and verification

Use seed 590, held-out object and person pairs and 32 separate pilot
scenes per wording. The shorter prompt solved 18 and 21 whole pilot
scenes versus 1 and 13 with an extra instruction. Copying an explicit
answer scored 246/256 and 256/256, above 95%. Both exact erasures,
five metric fixtures and 256 input ID versus embedding checks passed.
The first implementation changed the final projection shape and 0.1%
of BF16 logits differed. Keeping the original LM head call fixed
this before scoring. The main gate needed 85% rows and a 50% scene
floor with a Wilson lower endpoint over 50%. Direct missed on rows.
A complete rerun reproduced every logged score. A separate CPU parser
reconstructed each map and checked 2,048 rows across four arms.
Only open synthetic prompts were used.

## Reproduction

Use Python 3.12, PyTorch 2.10.0+cu128, Transformers 5.2.0,
tokenizers 0.22.2, NumPy 2.4.2 and safetensors 0.7.0 in the
topic venv. [Pinned model manifest](../dev/memory_fetch.py).
One RTX 4090, batch 64. The main 8,192 prompts took 21.05 s
including tokenization after loading, peak allocated 6,603,877,888
bytes. Loading, preflight and verification are extra. No updates.

```sh
export OUT=$(mktemp -d)
make fetch test preflight
make run verify audit
```
