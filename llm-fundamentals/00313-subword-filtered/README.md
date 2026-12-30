# F313 · Removing exact training matches from the eight-way panel

**Complete · Panel qualified** · [Plan](../tasks/00301-subword-filtered.md)
· [Selection](../dev/subword_filtered.py) · [Audit](../dev/audit313.py)
· [Tests](../dev/test_subword_filtered.py)
· Source `448699a1` · `exp/00313`
· [Results](/home/user/data/research/llm-fundamentals/exp_00313/001_filtered/verified.json)
· [Excerpts](/home/user/data/research/llm-fundamentals/exp_00313/001_filtered/review.txt)

**The third replacement panel was the first with zero exact
16-token matches across 768 excerpts.** [F309](../00309-subword-categories/README.md)
had 25 matches despite excluding duplicate stories. We kept its
sampler, seed 3091, word pairs and positions. Before each rerun
we excluded every occurrence of each known match from the
candidate pool. No model scores or manual judgments guided selection.

## Why one pass was insufficient

| Panel | Candidate windows remaining | Distinct sequences excluded so far | F257 hits | F281 passage hits |
|---|---:|---:|---:|---:|
| Original F309 | 414,879 | 0 | 25 | 2 |
| Replacement 1 | 414,672 | 25 | 2 | 1 |
| Replacement 2 | 414,660 | 27 | 1 | 0 |
| Replacement 3 | 414,655 | 28 | 0 | 0 |

Hits count selected excerpts. Every F281 hit also appeared in F257.
Each round checked 396,669,286 starts in [F257 training](../00257-subword-corpus/README.md)
and 17,571,840 across [F281](../00281-subword-matched/README.md).
No continuation, synopsis or passage-to-continuation boundary matched.

One excluded window about Lily playing outside in the snow appeared
**163 times in the candidate pool**. The first replacement still
matched a different snow passage and a sentence naming Lily’s big
sister Emily. The second matched a similar passage naming Emma.
Removing 28 distinct sequences excluded 224 candidate windows.

## What this qualifies

Each of 48 galleries used two different words from each of eight
categories. Across the 32 words, every within-category ordered
pair appeared twice in each orientation at positions 4 and 11.
The two sides shared no screened content stem.
All 768 stories were distinct, and replacing every marker with
“thing” left 768 distinct inputs.

Rerunning selection let excerpts move between compatible slots.
Of the 725 windows shared with F309, 651 stayed in place and 74
moved. The 43 new windows came from 43 new stories.

Use this panel in [F310](../00310-subword-breadth/README.md)
to test **lexical grouping**. Gallery 1 pairs driving a car with
riding a train, and pouring rain with a “storm cloud”. Shorter
phrases and individual words may recur in training. A successful
match could reflect word associations alone. Visual grounding
remains untested.

## Reproduce

Use the [listed inputs](Makefile), including the failed F309 panel.
Eleven tests, deterministic replay and both shared suites passed. The independent CPU
audit recounted all four panels and all 28 training matches.
The closed exam stayed sealed.

```sh
export OUT=$(mktemp -d)
make test preflight
```

Check [requirements](../tasks/00301-subword-filtered.json), then run

```sh
make run
make verify
cmp "$OUT/scores.json" "$OUT/verified.json"
```
