# F359 · Four fragments tell us more when they touch

**Contiguous passed. Both separated panels missed.**
· [Plan](../tasks/00347-subword-ordering.md) · [Requirements](../tasks/00347-subword-ordering.json)
· [Study](../dev/subword_ordering.py) · [Ranking](../dev/ordering_probe.py)
· [Tests](../dev/test_subword_ordering.py) · [Audit](../dev/audit359.py)
· [Offline viewer](../dev/tree_memory_browser/README.md)

**Split put all four pieces in the right order on 4,647 of 8,192
stories** when the pieces touched. Removing 16 subwords between
pieces reduced this to 504. Presenting four likely sentence
openings in isolation gave 559 exact orders among 6,291 stories.
The same students restored at least 99.98% of individual 16-ID
fragments on all panels. The ordering failure is visible even
when copying is excellent.

## Reconstruct a sequence from messages

Take [F348](../00348-subword-gap/README.md)'s open report stories,
excluding its pilot. The [F354](../00354-subword-relative/README.md)
direction probes used different text. Independently shuffle four
16-ID fragments per story. The first two tests start at the same
place. The sentence panel takes the first four eligible openings
following terminal punctuation and an uppercase word with at least
16 IDs before the next such boundary. This heuristic can miss or
misidentify boundaries. We did not fit any weights.

Each isolated fragment produces a message of two FP16 vectors.
Predict its previous and next teacher vectors. For a proposed link
i → j add two similarities. The first compares i's forecast of the
future with j, and the second compares j's forecast of the past with
i. The candidate with the highest total over three links wins. All
24 orders compete. Only summary vectors reach that scoring step.
Target normalization comes from separate validation pieces.
Ties resolve in shuffled presentation order. Different sequences can
make sense, but only the original order counts here.

| Method | Touching | Gap of 16 | Sentence openings |
|---|---:|---:|---:|
| Chance | 4.17% | 4.17% | 4.17% |
| Average | 4.27% | 4.05% | 3.99% |
| Displaced | 4.28% | 4.32% | 4.93% |
| Cosine | 4.79% | 4.09% | 4.45% |
| Mixed | 21.40% | 5.07% | 5.63% |
| Sibling | 29.05% | 4.46% | 4.37% |
| Coin | 22.63% | 5.51% | 6.14% |
| Ordered | 33.11% | 5.33% | 6.74% |
| Noise | 47.80% | 6.12% | 8.36% |
| Split | 56.73% | 6.15% | 8.89% |
| OrderedDelta | 22.84% | 4.47% | 4.82% |
| SplitDelta | 39.01% | 5.46% | 6.53% |

Average substitutes the validation mean forecasts. Displaced borrows
predictions from the next shuffled story. Cosine uses only undirected
teacher similarity. Delta subtracts the opposite request, which can
remove useful adjacency clues. Noise retains ordinary prediction
training and randomizes just the extra binary comparison.

## Interpret the test we registered

Ordered, the primary candidate, achieved 33.11% [32.12, 34.13] on
touching pieces and 57.67% of directed links, passing 20% and 40%.
Its paired exact-order gain over Coin was 10.47 points [9.74, 11.21].
All three controls also cleared the paired lower bound requirement.
The estimates use 5,000 resamples of stories. With gaps, Ordered gave
5.33% [4.87, 5.84] and just 26.00% of directed links. On sentence
openings it got 6.74% [6.12, 7.36] and 27.93% of links. Neither
showed a reliable improvement over Coin.

Split is a diagnostic. It achieved 75.97% of directed links on
touching pieces, 27.47% with gaps and 31.14% on sentence openings
against 25% by chance. Its pairwise precedence fell from 78.50%
to 52.71% with gaps, against 50% chance. This large drop suggests
that connecting parts of words and sentences helps. It does not
isolate grammar, vocabulary or long-term event structure individually.

## Can we remove the second stored target?

Replacing teacher outputs at ranking time with student messages
gave Split 56.63%, 6.18% and 8.77% exact respectively. Ordered got
32.93%, 5.37% and 6.77%. The teacher still influenced training.
The similar rates make student-only **inference** a useful cheaper
baseline. The exhaustive ordering step here is a four-fragment
diagnostic. It would scale factorially with more pieces.

## Repeat

Source 1e6ca7bb and viewer 1a496876. Use the 3090 and archived F348
and F354 inputs under DATA. Choose a fresh OUT and from this folder
run `make test preflight`, check the linked setup and admit before
`make run verify`. All six controls replayed the old forecasts.
Scoring twice from the saved models reproduced every result. The
independent CPU check reviewed all 90 rankings, denominator rules,
measurements and the main decision. Both dev suites passed.
Artifacts are under `~/data/research/llm-fundamentals/exp_00359/`.
