# F00076 · Should two small count trees share one memory budget?

**Complete · 2026-12-27** · [Plan](../tasks/00063-split-trees.md) · [Code](../dev/split_trees.py) · [Audit](../dev/check_split_trees.py) · [Makefile](Makefile)

**Two trees beat the pooled tree in all four streams, under the same
3.88 MB limit.** Weighting them by recent errors helped during long
visits. On short visits equal votes worked better. The first eight
characters after a switch accounted for most of the short-visit
advantage over pooled counts.

[Try the first eight switches](/home/user/data/research/llm-fundamentals/exp_00076/comparison.html) · [Results](/home/user/data/research/llm-fundamentals/exp_00076/summary.json) · [Independent checks](/home/user/data/research/llm-fundamentals/exp_00076/audit.json)

## Same observations, different allocation

Use [F00059](../00059-packed-branches/README.md)'s one pass over
Shakespeare (S) and then GPT-4 TinyStories (G). The first eight
characters of each document initialize the context. Each supplies
786,425 next-character observations. For a history of length zero
through eight we count its answers. Each deeper context adjusts
the forecast of its shorter suffix. An unseen ending keeps the
shorter forecast. We use eight times the number of distinct answers
as the weight of that shorter forecast. Order the contexts by
[F00057](../00057-branch-value/README.md)'s estimate of the information
they contribute per byte. Keep the longest affordable prefix of that
ranking and all answers to every retained context.

| Method | First tree targets | Second tree targets | Saved bytes including filter |
| --- | ---: | ---: | ---: |
| Pooled | 1,572,850 | — | 3,883,640 |
| Detected | 797,042 | 775,808 | 3,883,584 |
| Exact | 786,425 | 786,425 | 3,883,624 |

Detected uses [F00071](../00071-persistent-change/README.md)'s All rule.
The alarm confirmed after 83 story excerpts. The first 10,617 eligible
story targets had already gone to the first tree. Their assignments
never changed. Exact received the true training boundary. Each pair
gets 1,941,816 bytes per tree plus one eight-byte filter probability.
The budget includes file headers. Constructing each tree requires full
counts and more memory. The detector, code, temporary work buffers
and eight input characters are outside the inference budget.

## Results on text that changes without warning

Use [F00070](../00070-identical-endings/README.md)'s open streams.
Interleave equal blocks and use the actual last eight observed letters
even when some belong to the old text. Each predictor scores 131,064
targets in each stream. No reset or label at test switches. The filter
starts with equal weights, adjusts by the likelihood of the observed
letter and allows a 1/256 switch probability before the next one.
Equal uses the same two Detected trees with a fixed 50/50 probability
mixture. Scores in bits per character. Lower is better.

| Visit | First | Pooled | Tree 1 | Tree 2 | Equal | Detected | Exact |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 256 | S | 1.96729 | 2.28447 | 2.42840 | 2.01786 | 1.91479 | 1.91341 |
| 256 | G | 1.96837 | 2.28432 | 2.43071 | 2.01873 | 1.91576 | 1.91444 |
| 32 | S | 2.47982 | 2.66355 | 2.87790 | 2.40818 | 2.43149 | 2.43083 |
| 32 | G | 2.48629 | 2.66993 | 2.88308 | 2.41495 | 2.43645 | 2.43598 |

Both long streams cleared the primary 0.02 saving and per-source
limits. Both short streams then cleared the same limits. The advantage
of the exact training boundary over the delayed split stayed below
0.0014 in every stream.

| Visit | First | Overall saving | S | G | First eight | Later | Matched conflicts |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 256 | S | 0.05250 | 0.07588 | 0.02913 | 0.15779 | 0.04909 | 0.18467 |
| 256 | G | 0.05262 | 0.07706 | 0.02818 | 0.16577 | 0.04896 | 0.19375 |
| 32 | S | 0.04832 | 0.09248 | 0.00417 | 0.14557 | 0.01590 | 0.04709 |
| 32 | G | 0.04984 | 0.09358 | 0.00609 | 0.15083 | 0.01619 | 0.03443 |

Savings use Pooled minus Detected. The first eight and later groups
exclude the first visit. For conflicts, equal-weight each distinct
eight-character history that appears intact in both open sources
and has disjoint training answers. Then average the two sources.
There are 283 histories with long visits and 176 with short visits.

## Where to improve

On long visits, letting recent errors change the votes saved about
0.103 over Equal and also helped on conflicts. On short visits Equal
beat the same filter by 0.021–0.023 overall and 0.064–0.077 on the
conflicts. [F00070](../00070-identical-endings/README.md) saw that
reversal with Transformer banks too.

The first eight characters of each short return take about a quarter
of the test. They contribute about three quarters of Detected's gain
over Pooled. Nonetheless, their absolute cost is over 4 bits per
character, versus under 1.88 later. Equal does better on those first
eight and worse later. It is worth testing whether a possible switch
should also shorten the input history.

## Checks and limits

Run `make test run verify audit page` with the three referenced
archives. All 21 tests passed. Pooled matched the original file byte
for byte. The trigger matched every F00071 score through confirmation.
A repeat rebuilt the five tree files, four traces and all decisions
exactly. Each open stream matched F00070, with the same number of
conflicts. An independent scalar decoder traversed 2,621,280 tree
forecasts and recomputed both filters. The largest absolute difference
in any loss or probability was below 4.7 × 10⁻¹⁴. Browser checks
covered 1,536 letter selections including the first targets at switches.

These are the same two documents with one training order and several
ways of splicing the same tests. Packing happens after training. The
result leaves incremental compression, generalization to unseen texts,
and alarms under different training orders open.
