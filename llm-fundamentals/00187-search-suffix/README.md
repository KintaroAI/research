# F187 · Restoring a 32-byte suffix cleared the distant recall requirement

**Passed on these two synthetic probes · 29 December 2026** · Source `exp/00187` · Code `25f3ac19` · [Plan](../tasks/00175-search-suffix.md) · [Verified scores](/home/user/data/research/llm-fundamentals/exp_00187/001_suffix/verified.json)

**32 was the shortest tested common suffix that worked.** With
one dense final query, [F186](../00186-search-lookup/README.md)
solved 96/96 complete groups at start 1461 and 71/96 at 1462.
With the last 32 positions restored, 1462 reached 76 and 73 on the
two probes, barely passing. Both starts reached 96/96 on both
probes at 1,024 positions. Confidence-triggered retries also passed
but left many confident errors.

## What we reopened

Keep both frozen one-byte F185 readers. First compute the 2048-byte
prompt with F180 Time32. Replace the chosen suffix in **every**
layer. Start from its original inputs, compute fresh keys, queries
and values, and attend to the cached sparse past and the causal
part of the new suffix. Only the current and earlier bytes are
visible. This changes the hidden states that the question reads.
Skip restores the final byte and the one two steps earlier, leaving
the @ just before the last byte sparse. No retraining or closed exam.

Start 1461 solved every input under every condition. Here is 1462,
with report and additional probe separated by a slash. Each group
contains both question letters before and after swapping the labels.
Work is the count of extra allowed attention pairs per head per
layer, above the precomputed sparse pass. It omits projections,
kernel padding, cache construction and transfer. It is not timing.

| Restored positions | Right / 384 | Complete / 96 | Weakest band / 128 | Extra pairs |
|---|---:|---:|---:|---:|
| Last | 354 / 357 | 71 / 71 | 113 / 116 | 2,048 |
| Skip | 354 / 357 | 71 / 71 | 113 / 116 | 4,094 |
| 2 | 354 / 357 | 71 / 71 | 113 / 116 | 4,095 |
| 4 | 355 / 357 | 72 / 71 | 113 / 116 | 8,186 |
| 8 | 355 / 358 | 72 / 72 | 113 / 117 | 16,356 |
| 16 | 356 / 359 | 73 / 73 | 114 / 118 | 32,648 |
| **32** | **361 / 360** | **76 / 73** | **116 / 118** | **65,040** |
| 128 | 371 / 363 | 83 / 75 | 121 / 120 | 254,016 |
| 512 | 382 / 383 | 94 / 95 | 127 / 127 | 917,760 |
| 1,024 | 384 / 384 | 96 / 96 | 128 / 128 | 1,573,376 |
| 2,048 | 384 / 384 | 96 / 96 | 128 / 128 | 2,098,176 |

Qualification required 116/128 per band and 72/96 complete on both
probes. One report example correct with 32 was wrong at 128.
Reopening both question bytes alone made no difference to these
counts. The dependence extends farther back on this reader.

## Giving difficult questions more work

Stop if the most probable output byte has probability at least
0.99. Otherwise retry at 2, 32 and finally 2048. Each attempt
pays its full suffix cost. Decisions use no target labels.
We evaluated this policy from cached outputs of all attempts.

| 1462 probe | Stop counts at 1 / 2 / 32 / 2048 | Right | Complete | Mean extra pairs | Shuffled complete |
|---|---|---:|---:|---:|---:|
| Report | 368 / 0 / 3 / 13 | 365 | 81 | 75,961 | 71.74 |
| Additional | 373 / 0 / 2 / 9 | 360 | 73 | 53,204 | 71.51 |

Shuffling the same paid depths among questions 500 times gives a
retrospective control. The trigger helped most on the first probe,
where it also spent more than always restoring 32. It missed 19 and
24 errors with confidence at least 99%. Start 1461 always stopped
after a single row. Confidence alone is unsafe for deciding that
the entire answer has been recovered. These are the same two
synthetic sets as F186. No claim about ordinary language or speed.

## Verification

[Code](../dev/search_suffix.py) · [Tests](../dev/test_search_suffix.py) · [Makefile](Makefile).
Use F157, F185 and F186 archives with `make test preflight`, review
admission and run `make run verify`. FP32 on the 4090. Both endpoints
matched validation logits exactly. Explicit double-precision masking
within the FP32 reader matched within 0.000142. Editing the question
had zero effect on earlier states. Endpoint decisions matched F186
on all reports. Repeating the study reproduced all logits. Separate
rescoring checked confidence exits and work accounting. Four tests
and the topic suite passed. Next protect exceptional evidence in
the summary itself before paying to rerun a long suffix.
