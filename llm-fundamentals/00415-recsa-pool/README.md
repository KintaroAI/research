# F415 · Learning the tree keys helps, but a frozen language model loses accuracy

**Replacement failed. Distillation helped on ordinary text.**
[Plan](../tasks/00403-recsa-pool.md) · [Checks](../tasks/00403-recsa-pool.json)
· [Attention](../dev/recsa_core.py) · [Distillation](../dev/recsa_fit.py)
· [Scoring](../dev/recsa_eval.py) · [Run](../dev/recsa_pool.py)
· [Tests](../dev/test_recsa_pool.py) · [Audit](../dev/audit415.py)
· Source `00263e1b` · `exp/00415`
· [Verified arrays and scores](/home/user/data/research/llm-fundamentals/exp_00415/001_pool/verified.json)

**The learned tree reached the exact name on both prompts in 489
of 512 stories. It still lost 206 of those 489 pairs.** Seeing a
cue means at least one head placed it among the exact entries at
the answer position. It says nothing about how much weight that
head gave it, how the preceding hidden states changed, or which
connections carried the final decision.

## Change one operation inside a frozen reader

Use [F258](../00258-subword-dense/README.md)'s four-layer subword
Transformer on its open TinyStories panel. Change the earlier name
and require both versions to strictly prefer their own continuation.
The two single-ID completions share a causal forward. Ordinary text
uses 64 rows of 1,024 targets from the start of the report split.
Lower bits are better. The dense reference recovered all three prior
name counts. Its text cost here is for the smaller panel.

| Attention | Medium /128 | Far /128 | Transfer /256 | Both edits /512 | Median influence in bits | Bits per subword |
|---|---:|---:|---:|---:|---:|---:|
| Dense | 118 | 93 | 160 | 371 | 7.24 | 2.01075 |
| Latest | 4 | 1 | 0 | 5 | 0.07 | 2.17160 |
| Mean | 73 | 66 | 122 | 261 | 5.00 | 2.55087 |
| Learned | 79 | 62 | 144 | 285 | 4.92 | 2.41131 |

Learned needed at least 334 pairs, band counts 80, 80 and 128,
and no more than 2.03075 bits. The shortfall against Dense was
16.80 percentage points [11.91, 21.68] and .40055 extra bits
[.38358, .41658]. Compared with Mean, Learned improved by
4.69 points [0.00, 9.18]. The lower bound touches zero, so the
stronger evidence for learning keys is the .13957 bits saved
[.12159, .15903]. The held attention KL summed over levels
and averaged over heads and layers fell from 1.3404 to .9030
on a sample from 16 report rows. Intervals use 5,000 paired
resamples of stories or windows, conditional on one model start.

The Latest control simply opened the most recent branches. It
did better than both content selectors on ordinary prediction
and saw the cue in only 8 of 1,024 prompts. Mean saw 967 and
Learned saw 989. A combined reader could reserve some exact recent
tokens and spend the rest of its budget on search. First test
[adapting the whole reader](../00420-recsa-adapt/README.md).

## What the tree actually did

Implement the selection and first training stage in
[RecSA](https://arxiv.org/html/2611.07232v1) §§3, A and E at small
scale. Each head at every layer gets a chronological tree. Summarize
eight normalized keys before rotary positions and average the
values. At each level open up to eight branches including the
one containing the current position. The current branch cannot
compete or contribute a summary. Keep other unopened summaries,
rotate by rank within each level and use one softmax over the
resulting partition. The one-head-per-KV design here makes each
ranking an individual head's decision. We keep F258's rotary base,
head width and trained projections. No separate local window or
correction for coverage size.

The implementation constructs the full input tree once, including
upper levels a shorter prefix would expand completely. At the last
query it scored 16 + 64 + 64 candidates per head. Only 128 entries
reached the softmax, including 64 exact tokens. Average valid scores
and output entries were 113.75 and 99.72, respectively, over the
1,024 query positions. These are logical counts. The reference
implementation also processes padding, gathers separate candidates
per query and materializes their vectors. The full scoring pass
took 27.4 seconds with Learned versus 1.1 for optimized Dense on
the RTX 3090. These single runs include extra instrumentation in
the tree. They cannot support a speed claim.

Train only 24,968 pooler parameters in two phases of 400 updates
each, four rows per update, with the same 1,600 training rows
in both. Use a smaller selection budget of four while distilling
candidate probabilities from dense attention. The second phase
trains the MLP with a penalty on common shifts. Use ordinary text
and no evidence labels. Training took 25.35 seconds. The main
Transformer remained frozen. No long-context extrapolation was tested.

## Reproduction and checks

Use the F257 and F258 archives, F228 and F242 name cases and F146
cache. Supply the original TinyStories source files as in F258.
In this directory, with a fresh output directory, run

```sh
export OUT=$(mktemp -d)
make test preflight CACHE=/tmp/tinystories-f146
# After admission
make run verify CACHE=/tmp/tinystories-f146
cmp "$OUT/scores.json" "$OUT/verified.json"
```

Three unit tests and eight admission groups passed. A separate CPU
walk computed unpadded prefixes and a coverage matrix counted
every past token exactly once. Dense expansion matched full
attention. Altering future tokens left earlier outputs unchanged,
destroying planted values removed their signal, and disposable
steps changed only the intended variables. Fresh-process checkpoint
replay matched scores, followed by a separate CPU recount of all
three comparisons. This is a self-review. The closed exam stayed sealed.
