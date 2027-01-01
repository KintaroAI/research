# F604 · Which record should I open?

[Plan](../tasks/00592-memory-reader-choices.md) · [Admission](../tasks/00592-memory-reader-choices.json) · [Inspect decisions](/home/user/data/research/2027-01-01-continuous/choices.html) · [Try your own question](../../CONTINUOUS_MEMORY.md#let-the-frozen-reader-choose)

The frozen reader answered 193/2,048 valid questions with the required evidence. The supplied records gave 1,214 correct answers. The scripted path and readout in F603 gave 2,044. On 1,390 valid questions the first action was to finish with just the box color.

## Decision

Keep the journal. This menu and answer prompt failed. Two failures have to be isolated before spending more on search. First, the reader fails to interpret short ownership statements even with the correct evidence. Second, it treats an incomplete history as a reason to stop, even when it can request more. The clearest case of the latter is the original owner's city. Supplying the evidence gave 512/512 correct cities. Qwen followed all required links only six times.

## What was visible

Reuse [F603](../00603-memory-transfer-history/README.md) without new writes. Hold out the same names and verbs relative to F602. The two verb families share people, wording of the question and underlying situations. Only the stored roles and item association are visible to Qwen. The original transfer sentence is absent. This tests reasoning on labeled fields rendered into short English, with an explicit item and activity key. It does not measure recognition of an activity.

The question supplies the starting item. Open its box automatically. In a single working context show the question, results already in hand and a shuffled list of legal actions. Qwen can open either handover, look up the latest city of a returned person or finish. Two additional reads at most. No repeating an action. Rebuild the prompt after each read. Take the highest logit among the offered letters. Ties stop the policy as invalid. A separate final prompt asks for a single name, city or Unknown. The exact same answer prompt also receives the correct stored records or no records. Ties at this stage give no answer. Scoring permits an extra read but charges for it. Checking the intermediate owner requires both transfers, in either order.

The reader processed all 256 histories in batches of independent, unpadded prompts. No gradients, state shared across prompts or original evidence text. Every read used a cutoff in the restored index. Missing cases hide one entire second-round record but pay its lookup cost. Conflicting cases use the later cutoff after the repeated and disagreeing reports. The two adverse questions match the clean wording for current and original owners respectively. The first prompt, menu and action agreed on all 1,024 matched cases. The intervention only becomes visible after a relevant read.

## Findings

Counts out of 512 per question. “Enough” requires all evidence even when the answer was incorrect. “Exact” also excludes extra reads. “Strict” requires a correct response with sufficient proof and no operation tie. “Given” supplies the required addresses. It can reveal the city of the correct person even when the initial prediction fails. “Off” supplies no evidence. Unknown is correct only in the last two rows.

| Question | Enough | Exact | Answer alone | Strict | Given | Off |
|---|---:|---:|---:|---:|---:|---:|
| Initial owner | 201 | 165 | 94 | 93 | 180 | 0 |
| Middle owner | 3 | 3 | 0 | 0 | 22 | 0 |
| Current owner | 94 | 56 | 94 | 94 | 500 | 0 |
| Initial owner's latest city | 6 | 6 | 6 | 6 | 512 | 0 |
| Missing transfer | 94 | 48 | 492 | 70 | 512 | 512 |
| Conflicting reports | 201 | 85 | 512 | 198 | 512 | 512 |

* Required evidence was missing on 1,744 valid cases. In 1,534 the reader finished early. Another 110 valid replies were wrong despite having sufficient records. There were 34 action ties on valid cases. These categories can overlap. Menu restriction changed zero top tokens including the tie convention. The model said Unknown on 1,743 valid cases. It rarely produced a useful later question.
* 1,004/1,024 adverse answers looked correct without checking the path. Only 268 had the required proof and a valid choice. Turning memory off gave 1,024 Unknown replies. A strong refusal score alone would have selected the wrong system.
* Neither the selected nor supplied arm solved a single complete 16-question pair in either family. The F603 script solved 63/64 per family. On valid questions, supplied records recovered 1,044 failures but lost 23 strict successes. The strict rate was 49.85 percentage points below supplied answers (95% interval 47.66 to 52.00) and 90.38 below the script (88.57 to 92.09). Answer accuracy alone beat no memory by 9.47 points (7.76 to 11.18). Resample 64 matched situations with both families together, 5,000 draws at seed 6040.
* Initial and middle answers failed the 80% supplied-evidence floor in pilot and main. Limit routing conclusions there to actual evidence retrieval. Their answers cannot establish what better search alone could achieve. The final owner and city passed that floor but failed retrieval. No claim about other prompts, unrestricted reasoning or a trained controller follows.

## Cost and checks

Across all 3,072 questions the policy made 4,046 menu decisions, followed by 3,072 response calls. It used 642,406 input positions including answers. Supplying the correct records used 226,831 positions and memory off used 157,696, both with 3,072 answers. The policy issued 4,468 lookups visiting 54,868 nodes, versus 7,168 supplied lookups visiting 88,270. It saved reads by stopping early. The F603 cost of writing is common and excluded. The full comparison took 115.22 seconds after model load and peaked at 6.85 GB allocated on one RTX 3090.

Before admission a reviewer caught a design issue. Row-based shuffling let the first menu change across otherwise identical questions. Preserve the original pilot in `001_choices` and use only the requalified `002_choices` with the order set by the visible activity and item. Both are open pilots. The corrected pilot checked 384 cases including 128 matched first decisions, all reference requests, timing, updated cities and 1,644 prompts. Correct literal records survived the full interface. The independent CPU reconstruction reproduced both splits and rejected 42 corruptions per split. The main wrapper exited with status 143 after writing all rows. A separate successful GPU replay produced byte-identical rows and scores on both splits. Chromium exercised all 3,072 cases at each of two widths.

[Menu and summaries](../dev/memory_policy.py) · [Questions](../dev/memory_choice_cases.py) · [Reader](../dev/memory_choices.py) · [Scores](../dev/memory_choice_scores.py) · [Independent audit](../dev/memory_choices_audit.py) · [CLI](../dev/memory_ask.py) · [Viewer](../dev/memory_choice_page.py) · [Files](/home/user/data/research/llm-fundamentals/exp_00604/002_choices/)

Use the F603 environment, journal and row logs. Frozen Qwen revision `aa8e7253`, batch 48, menu seed 604. Inference code `4e696604`, integrated tag `exp/00604`. From this directory, with the canonical F603 outputs or SRC pointing to an exact replay of both splits, run

```sh
export OUT=$(mktemp -d)
make fetch test pilot
make run verify audit
make page PAGE="$OUT/choices.html"
make ask
```
