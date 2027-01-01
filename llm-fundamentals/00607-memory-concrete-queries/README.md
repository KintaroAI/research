# F607 · Ask about a miniature example first

[Plan](../tasks/00595-memory-concrete-queries.md) · [Checks](../tasks/00595-memory-concrete-queries.json) · [Interactive replay](/home/user/data/research/2027-01-01-continuous/questions.html)

**On fresh wordings the miniature examples got 421 of 768 requests
right. The F606 example prompts got 289 and a keyword rule got 368.**
The improvement over the rule is uncertain. Even after four consistent
readings the model could choose the wrong person or the wrong property.

## An answer that means a request

Suppose someone asks where the original owner of the coin is today.
Qwen reads these three records about an invented coin.

| Role | First story | Second story |
|---|---|---|
| Original | Alice in Toronto | Ben in Singapore |
| Middle | Ben in Houston | Jane in Toronto |
| Final | Jane in Singapore | Alice in Houston |

The words Toronto and Singapore in the respective stories both mean
“look up the original owner's latest location”. The computer can take
that instruction to the real journal, check its evidence and give the
actual answer. None of these six words appears in the real names or
cities. The real activity, item and cutoff are supplied. Qwen gets
only a fictional story, the question and the item.

Evaluate each story with both line orders. Decode the highest scoring
of six first tokens, then check that all four readings imply the same
request. Decline ties and disagreements. Compare the four calls with
the four calls in [F606](../00606-memory-question-program/README.md),
a literal rule and the supplied program. Also check the two orders of
the first story and both stories in normal order separately. A damaged
decoder maps each of the four answers to the following owner cyclically.

## Test the request before opening the journal

The 12 pilot wordings yielded 121 correct requests and 35 declines for
156 questions. The first story alone in its original order got 148.
The 48 wordings from F606 are now development data. Another author
provided 48 more without seeing the original templates. Each combination
has eight phrasings, each applied to 16 objects. The prompts, examples,
literal rule and scorer were fixed before reading the second bank.
There was no exact overlap between fresh and earlier phrasings.
Fifteen of the 24 new location templates omit “city”.

| How the request is inferred | F606 correct /768 | Fresh correct /768 | Fresh wrong | Fresh declines | Perfect fresh /48 |
|---|---:|---:|---:|---:|---:|
| F606 examples | 339 | 289 | 100 | 379 | 14 |
| Literal rule | 544 | 368 | 400 | 0 | 23 |
| First story in both orders | 485 | 449 | 144 | 175 | 20 |
| Both stories, normal order | 508 | 492 | 200 | 76 | 23 |
| All four readings | 471 | 421 | 101 | 246 | 17 |
| Rotate the decoder | 15 | 31 | 491 | 246 | 1 |

The fresh gain over the F606 example prompts was 17.19 percentage points
(95% interval 7.03 to 27.60). Over the literal rule it was 6.90
(−7.94 to 21.35). On previously seen phrasings these were 17.19
(4.56 to 29.30) and −9.51 (−24.35 to 5.47). Each interval resamples
entire phrasings within each meaning, 5,000 times at seed 6070.
Only eight phrasings per meaning. The new bank differs in many ways,
so the drop in literal accuracy cannot be attributed to any one word.

| Fresh requests /128 | First name | First city | Middle name | Middle city | Last name | Last city |
|---|---:|---:|---:|---:|---:|---:|
| F606 examples | 77 | 22 | 102 | 2 | 53 | 33 |
| Literal rule | 32 | 64 | 16 | 32 | 112 | 112 |
| Four readings | 92 | 73 | 97 | 19 | 79 | 61 |

* Just the first call was correct on 512 fresh questions. Reversing
  order changed at least one decision for 241. Changing identities did
  so for 164. These counts overlap. At least one restricted tie occurred
  on 31 questions. The unrestricted top token matched the restricted
  answer in all calls, counting a tie as empty.
* All four readings agreed on 522 fresh questions. Of these, 421
  (80.65%) were correct, up from 71.10% among the 692 requests
  accepted using two stories in normal order. The additional calls
  lost 71 correct requests and removed 99 wrong requests. Agreement
  on the wrong answer happened 101 times. For example, “Who passed
  the coin to the person who later passed it on?” consistently
  selected the middle owner.
* Of 240 location questions omitting “city”, four readings got 102
  correct and the rule got 128. Of 144 containing it, they got 51
  and 80. No meaning reached the required 80% of all requests.

## Actually use the request

Use [F606's executor](../dev/memory_execute.py) on the [F603 journal](../00603-memory-transfer-history/README.md),
requiring the right program, result and exact evidence. These numbers
repeat each phrasing across histories. They are separate from the
language test. A missing second transfer or conflict in the first
transfer must trigger the right read before a decline can count.

| Fresh bank | Valid /24,576 | Missing /8,192 | Conflict /8,192 |
|---|---:|---:|---:|
| F606 examples | 9,285 | 2,776 | 3,160 |
| Literal rule | 11,764 | 7,168 | 3,072 |
| All four readings | 13,415 | 4,436 | 5,308 |
| Rotated decoder | 1,006 | 512 | 0 |
| Given request | 24,528 | 8,192 | 8,192 |

On valid histories, 11,132 failures arose before the lookup and
29 more from the stored records. All adverse requests were declined.
Crediting the refusal message alone would add 1,239 missing and
972 conflicting responses with the wrong program. Both strict rates
missed 95%. Keep the method experimental. Next test memory from
a natural fragment without a supplied address.

## Work and reproduction

Each neural method used 3,072 calls per bank after reusing identical
prompts. The four readings used 356,224 prompt positions on fresh
questions and 358,272 on earlier ones. The example prompts used
414,592 and 416,640. Journal execution on valid fresh questions took
44,818 logical reads and 550,333 tree visits. As in F606, we cache
all allowed paths for audit. The model never sees them. Restricting
the decisions to six programs and knowing what the item is make this
a small controlled test.

Use frozen Qwen2.5-3B-Instruct at F590's revision on GPU 0, batch 48.
Comparison code at `406d4f1d`, fresh questions at `782fc265`. Main
comparison 166.59 seconds after load, peak allocation 6.94 GB.
The independent CPU audit matched all 9,216 main paths, both sets of
intervals and every decision. Fourteen deliberate corruptions per
split were rejected. Fourteen unit tests passed.

[Question banks](../dev/memory_novel607.json) · [Original phrasings](../dev/memory_paraphrases.json) · [Stories and decoder](../dev/memory_concrete_text.py) · [Inference](../dev/memory_concrete.py) · [Metrics](../dev/memory_concrete_scores.py) · [Prompt counts](../dev/memory_concrete_summary.py) · [Audit](../dev/memory_concrete_audit.py) · [Viewer](../dev/memory_concrete_page.py) · [Logs](/home/user/data/research/llm-fundamentals/exp_00607/001_queries/)

From this directory with F603 available, use fresh output paths.

```bash
export OUT=$(mktemp -d)
make fetch test pilot
make run verify audit details
make page HTML="$OUT/questions.html"
```

The standalone viewer matched all 1,536 questions, 12,288 word score
sets and 5,120 eligible paths in offline desktop and mobile browser
checks. It also passed a narrow 320-pixel layout check. The page
contains results for inspection. It does not run a model.

A second GPU pass reproduced both splits' predictions, paths and scores
byte for byte. The entire comparison is available at `exp/00607`.
