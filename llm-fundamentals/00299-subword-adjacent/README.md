# F299 · Does simple adjacency teach a category?

**Complete · Family test passed**
· [Plan](../tasks/00287-subword-adjacent.md)
· [Study](../dev/subword_adjacent.py)
· [Methods](../dev/adjacent_probe.py) · [Tests](../dev/test_subword_adjacent.py)
· [Audit](../dev/audit299.py)
· Code `2e17efee`, `ff03ecab` · `exp/00299`
· [Results](/home/user/data/research/llm-fundamentals/exp_00299/001_adjacent/verified.json)

**Four-way animal matching reached 49.70% with ordinary consecutive
text.** Replacing the second part with another passage from the same
batch cut it to 28.27%. Training for retrieval alone left the tree
unable to read either old or new writes reliably.

## Take away training metadata

Start at [F263 Mean](../00263-subword-recursion/README.md). Sample
262,144 raw training offsets in 1,024 batches of 256. Each model
gets the same eight passes, 8,192 updates on a 3090. Match the
64-ID passage and next 16 IDs in both directions. No story name,
synopsis or boundary information enters training. Some pairs can
span stories. Rotate shifts partners by one row. Protected adds
[F289](../00289-subword-preserve/README.md) practice reading each
text from both original and current writes.

## Test a different word in a different story

Reuse [F290](../00290-subword-neighbors/README.md)'s 336 queries
in 42 balanced galleries. Chance is 25%. Match dog to puppy,
cat to kitten, rabbit to bunny and horse to pony in both directions.
“Fixed” puts each candidate word into a common setting. The joint
column opens a separate F263 packet and also requires all 16
destination IDs.

| Key | Intact | Replace with pet | Fixed | Shuffled context | Pooled top five precision | Joint |
|---|---:|---:|---:|---:|---:|---:|
| Rotate | 28.27% | 26.19% | 24.55% | 21.73% | 25.71% | 24.40% |
| Adjacent | 49.70% | 26.19% | 76.04% | 57.44% | 51.67% | 44.64% |
| Protected | 46.73% | 25.89% | 69.49% | 52.68% | 46.85% | 42.56% |

Across 5,000 paired gallery resamples stratified by orientation,
Adjacent scored 49.70% [44.05, 55.65]. It beat Rotate by
21.43 points [13.10, 29.76], F263 by 26.49 [18.75, 34.23],
trigrams by 29.91 [21.88, 37.80] and neutral by 23.51
[18.75, 28.27]. Both learned keys passed the family test with
336 distinct keys. Direction and orientation scores all exceeded
chance. On the stricter 20 galleries they got 44.38% and 43.75%.

Names can override the family. Matching the same name raised
Adjacent to 79.46%. Moving that name to a distractor cut it to
16.37%. Protected got 70.54% and 26.49%. The earlier curated
Next reached 60.42% intact, but training batches, selection,
hardware and offsets changed together.

## What can the same reader still recover?

Read 2,048 original 64-ID report passages. Compare the new
decoder on old packets and on its own current packets. For
search use the [F278](../00278-subword-expanded/README.md) matched
two-way synopsis and random four-way sets.

| Training | Old tokens | Current tokens | Current exact passages | Matched two-way | Random four-way |
|---|---:|---:|---:|---:|---:|
| Rotate | 5.85% | 1.45% | 0% | 51.17% | 25.42% |
| Adjacent | 20.22% | 1.87% | 0% | 52.64% | 67.92% |
| Protected | 98.81% | 97.56% | 34.28% | 54.49% | 72.75% |

Swapping Protected packets reduced token accuracy to 1.39%
on both sets. Protected passed the retention tests in isolation.
On the family task its gap to Adjacent was −2.98 points
[−8.33, 2.38]. This misses the five-point lower bound for the
combined claim. All synopsis results missed the 60% target.

Seven tests, exact same-card terminal replay, CPU recount and
both shared suites passed. One run, four familiar word pairs.
See [F310](../00310-subword-breadth/README.md) for broader coverage.

## Reproduce

Use the [archived inputs](Makefile) and a new output directory.
The closed exam stayed sealed.

```sh
export OUT=$(mktemp -d) CUDA_VISIBLE_DEVICES=0
make test preflight
```

Check [requirements](../tasks/00287-subword-adjacent.json), then run

```sh
make run verify
cmp "$OUT/scores.json" "$OUT/verified.json"
```
