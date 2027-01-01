# F605 · Does labeling the two sides of a handover help?

[Plan](../tasks/00593-memory-role-display.md) · [Admission](../tasks/00593-memory-role-display.json) · [Compare four displays](/home/user/data/research/2027-01-01-continuous/display.html)

**With the correct evidence, explicit labels improved valid answers from 1,214 to 1,678 of 2,048. Reversing the same lines gave 1,862.** Both displays still failed the intermediate owner test. The reader had the right records. No search change could remove this error on the same inputs.

## Method

Use the frozen [F604](../00604-memory-reader-choices/README.md) reader, stored answers from [F603](../00603-memory-transfer-history/README.md), and actual questions and supplied evidence from F604. Preserve the one-token readout, instruction to return Unknown on insufficient evidence, box contents, location and cutoff. Change just how each returned transfer is written. No role corrections.

| Display | Example for a handover from Bob to Alice |
|---|---|
| Sentence | Round 1 of the red box changed the owner from Bob to Alice. |
| Labels | The red box. · Owner before round 1: Bob. · Owner after round 1: Alice. |
| Reverse | The red box. · Owner after round 1: Alice. · Owner before round 1: Bob. |
| Swapped | The red box. · Owner before round 1: Alice. · Owner after round 1: Bob. |

Dots between fields represent newlines. Labels and reversed labels give the same facts. The last control exchanges just the names and can invalidate a chain. A correct literal reader given these records could recover 2,045/2,048 original answers by following F603's supplied addresses. It is important to distinguish the capability of the reader from that of the journal.

## What Qwen answered

Each question type has 512 examples. Whole-pair scores require all 16 valid questions from both histories. There are 64 pairs per verb family, using the same underlying situations. Count a top tie as failure.

| Display | Initial | Middle | Final | City | Valid /2,048 | Complete /64 per family |
|---|---:|---:|---:|---:|---:|---:|
| Sentence | 180 | 22 | 500 | 512 | 1,214 | 0 |
| Labels | 504 | 150 | 512 | 512 | 1,678 | 1 |
| Reverse | 511 | 327 | 512 | 512 | 1,862 | 15 |
| Swapped, against original targets only | 1 | 417 | 0 | 512 | 930 | 0 |

* Labels recovered 466 answers and lost two versus sentences. The gain was 22.66 percentage points (paired 95% interval 20.41 to 24.90). Reverse recovered 654 and lost six, a 31.64 point gain (28.96 to 34.28). Resample 64 situations, keeping families together, 5,000 draws at seed 6050. All 512 missing and 512 contradictory questions returned Unknown in every arm. Their transfer fields were unavailable. The unchanged baseline also abstains on every such case with no memory.
* For 1,021 first and last questions both stored names were nonempty and distinct. Qwen followed the recorded answer 1,014 times, the changed answer 1,019 times and both on 1,014 cases. This passes the 80% paired reversal floor. Unreadable and identical names were excluded only for that diagnostic.
* The middle question missed the 80% floor in both orders. On valid questions Unknown occurred 502, 66 and 117 times for sentence, labels and reverse. Reverse also missed the 5% false refusal goal. Supplying the correct city alone is a shortcut. No evidence of improved autonomous search follows.

## Why the middle remains difficult

A [post hoc recount](../dev/memory_display_errors.py) compared wrong answers with the original three owners. Among 512 middle questions the ordinary labels elicited the **final** owner 276 times. Reversing lines reduced this to six. Only 108 answers were correct in both orders. Of 509 cases with all four role fields correct, just 150 and 326 respectively gave the right answer. This is a presentation problem even with a perfect upstream record.

For A → B → C, exchanging the names inside both transfers produces B → A and C → B. The chain no longer agrees. The original middle owner B is now printed first and last. Qwen still returned B 417 times, exceeding both valid presentations. This makes positional copying plausible. The response counts alone cannot establish which internal computation produced them. Use an explicit consistency check when both sides must agree.

## Cost and verification

Each display consumed 3,072 logical Qwen calls. Sentences took 226,831 input positions. Each labeled display took 239,628. These are readout costs with supplied evidence, excluding journal creation and record selection. Time for all four was 106.02 s after model load with 6.71 GB peak allocation on an RTX 3090.

The 384 pilot cases used different names than the main set. The setup recovered all 640 transfer fields in both line orders, reversed all 128 eligible single-transfer targets, preserved the F604 presentation and checked 1,536 actual token inputs. The main run recovered all 3,072 original top-two predictions. The independent audit reconstructed the counts and intervals and rejected seven corruptions on each split. Chromium exercised 3,072 views at each of two widths.

[Renderer and scoring](../dev/memory_display_text.py) · [Model runner](../dev/memory_display.py) · [Independent audit](../dev/memory_display_audit.py) · [Replay page](../dev/memory_display_page.py) · [Logs](/home/user/data/research/llm-fundamentals/exp_00605/001_display/)

Use F604's environment and exact output rows, frozen Qwen revision `aa8e7253`, batch 48. Source `c7e9fc4a`, integrated tag `exp/00605`. GPU replay produced identical rows and scores on both splits. Open cases only. From this directory

```sh
export OUT=$(mktemp -d)
make fetch test pilot
make run verify audit errors
make page PAGE="$OUT/display.html"
```
