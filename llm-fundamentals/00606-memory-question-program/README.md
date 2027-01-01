# F606 · Translate a question into two choices

[Plan](../tasks/00594-memory-question-program.md) · [Checks](../tasks/00594-memory-question-program.json) · [Questions](../dev/memory_paraphrases.json)

**Four examples raised reliable interpretation from 206 to 339 of 768 distinct questions. A small literal rule got 544.** The executor given the right request answered 24,528/24,576 valid cases with the right evidence. The frozen model still struggled to recognize a request before reading the journal.

## Which part makes the decision?

[F604](../00604-memory-reader-choices/README.md) let Qwen decide each step. [F605](../00605-memory-role-display/README.md) found that Qwen often misunderstood two consecutive handovers even with the right evidence. Here Qwen sees the question alone. One prompt selects First, Middle or Last. Another selects Name or City. Repeat each with the choices reversed. Execute only if both orders agree with no top ties. No answer choices, people or facts from the history are shown to the classifier.

The executor uses the supplied item, activity and cutoff from [F603](../00603-memory-transfer-history/README.md). It opens the contents link, then the chosen handover. For the middle owner it requires both reports to agree. City questions add one lookup of that person's most recent visit, up to four lookups overall. A missing second handover is charged then hidden. A later conflicting report has two witnesses. No memory writes or learning took place in this comparison.

## Distinct questions

There are 48 independently written phrasings, each filled with 16 items. Fix prompts and the literal rule before opening that file. The author knew the six meanings. Both city and name templates use familiar vocabulary. Every city wording contains “city” and no name wording does. One last-owner question matches an example apart from the noun. One pilot template overlapped a main wording and was replaced in the pilot before either ran. The four examples show person requests at all three times and the city of the first owner. Later owner cities were absent as pairs of labels. The two heads see their own labels separately, so neither component is itself new.

Counts require both choices right in both orders, out of 128 per column. The final column requires all 16 items per wording.

| Interpretation | First name | First city | Middle name | Middle city | Last name | Last city | Total /768 | Perfect /48 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Definitions | 119 | 0 | 3 | 16 | 18 | 50 | 206 | 8 |
| Four examples | 67 | 43 | 95 | 8 | 71 | 55 | 339 | 14 |
| Literal rule | 112 | 96 | 32 | 48 | 128 | 128 | 544 | 34 |
| Given request | 128 | 128 | 128 | 128 | 128 | 128 | 768 | 48 |

* The examples gained 17.32 percentage points (95% interval 4.56 to 29.69). Resample whole phrasings within each combination, 5,000 times at seed 6060. This is uncertainty over just eight authored phrasings per combination. The middle city and first name regressed. No autonomous method passed 80% in each column.
* From the [individual word decisions](../dev/memory_program_summary.py), definitions got time right on 328 questions and property on 482 across orders. Examples reached 472 and 600. The main scorer's time and property counters require the joint decision to exist, so they include failures due to a tie in the other component. These independent counts use the raw outputs instead.
* With examples the ordinary order got 423 programs right, the reverse 459. On 57 questions at least one decision tied. Another 228 disagreed across orders without ties. For definitions those counts were 334, 313, 47 and 314. The restricted choice and unrestricted top token agreed in all prompts including the tie convention.

## Answering with the selected program

Each item occurs in multiple histories. Report end-to-end performance separately from distinct questions. Strict scoring requires the intended program, exact witnesses and correct answer or precise refusal. Withholding a report and adding a conflict each test two question types. These repeated executions are not independent language tests.

| Method | Valid /24,576 | Missing /8,192 | Conflict /8,192 | Valid program errors | Remaining record errors |
|---|---:|---:|---:|---:|---:|
| Definitions | 6,617 | 2,188 | 3,804 | 17,948 | 11 |
| Examples | 10,741 | 3,980 | 3,536 | 13,816 | 19 |
| Literal rule | 17,385 | 8,192 | 6,656 | 7,168 | 23 |
| Given request | 24,528 | 8,192 | 8,192 | 0 | 48 |

The examples arm declined all adverse cases, often through its own uncertainty. Even matching the refusal reason would credit 1,022 extra missing and 2,560 extra conflicting questions because the chosen property could be wrong. Valid abstentions numbered 9,174. Tracing the request matters more than guess accuracy for this application.

## Work and verification

Four model calls per distinct question, 3,072 per neural method. Definitions used 272,256 input positions and examples 416,640. Without reusing identical prompts across valid questions alone, this would require 98,304 calls per method and 8,712,192 or 13,332,480 positions respectively. The examples arm issued 40,209 logical lookups visiting 494,621 nodes on valid questions. Uncertainty suppresses work. The oracle used 69,592 lookups visiting 853,896 nodes. The audit cache evaluates all six programs across all 1,536 item and intervention conditions. Only the chosen path is charged for deployment. The model never sees this cache.

The main run took 75.27 seconds after model load and peaked at 6.94 GB allocation. The pilot used 12 phrasings, 13 items, 156 distinct questions and 1,248 prompts. All six reference programs worked on literal facts and the altered fields, missing reports and contradictory evidence were detected. The independent CPU audit checked 9,216 main paths and the scores, rejecting six corruptions per split.

[Prompts](../dev/memory_program_text.py) · [Executor](../dev/memory_execute.py) · [Inference](../dev/memory_program.py) · [Evidence](../dev/memory_program_cases.py) · [Scoring](../dev/memory_program_scores.py) · [Audit](../dev/memory_program_audit.py) · [Interactive reader](../dev/memory_program_ask.py) · [Logs](/home/user/data/research/llm-fundamentals/exp_00606/001_program/)

Use the F603 journal and environment on GPU 0. Frozen Qwen2.5-3B-Instruct revision `aa8e7253`, batch 48. Prompts and rule at `100f96ac`, comparison at `effbf2bf`. Open data only.

```sh
export OUT=$(mktemp -d)
make fetch test pilot
make run verify audit details
make ask
```

The second GPU pass reproduced all three main files byte for byte. Eleven unit tests passed. The six-question interactive example opens the first day's saved journal. It exposes disagreements instead of using one of the two outputs silently. See tag `exp/00606` for the full implementation.
