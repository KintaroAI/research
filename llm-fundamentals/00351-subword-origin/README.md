# F351 · Remove every marked noun before building the tree

**Context passed · A simpler word count did better** · [Plan](../tasks/00339-subword-origin.md)
· [Study](../dev/subword_origin.py) · [Hierarchy](../dev/word_hierarchy.py)
· [Tests](../dev/test_subword_origin.py) · [CPU recount](../dev/audit351.py)

**Replace each noun with “thing” and a learned 18-byte message still
gives the right group for 43 of 64 nouns after averaging. A plain bag
of surrounding subwords gives 48.** This substantially changes the
interpretation of category structure in natural passages.

## What the encoder can see

Use the same 24 occurrences per noun as [F350](../00350-subword-grouping/README.md).
Replace only the marked position. For example, a passage about playing
a musical instrument may include words about playing or listening
after removing the name of the instrument. Group those responses using
the **original word identity**. Neither the missing noun nor its
category enters the encoder. The evaluation still relies on knowing
which passages to average for each word.

The fixed encoder maps each 16-token passage to 512 scores and chooses
16 active symbols. Average their binary indicators. For the plain bag,
mark the vocabulary IDs present in each passage once, then average.
For Table use the original 128-coordinate input embedding directly.
For Isolated repeat each word 16 times and apply the fixed network.
Every comparison subtracts the mean profile and normalizes before
average-linkage clustering. Evaluate cross-bank partners separately.

| Representation | Tree purity | Other bank correct |
|---|---:|---:|
| Plain bag, intact | 67.56% | 73.44% |
| Plain bag, noun hidden | 61.07% | 75.00% |
| Initial binary, noun hidden | 36.64% | 26.56% |
| Rotated binary, noun hidden | 18.90% | 21.88% |
| **Adjacent binary, noun hidden** | **52.03%** | **67.19%** |
| Adjacent continuous, noun hidden | 46.10% | 68.75% |
| Adjacent binary, intact from F350 | 53.74% | 60.94% |
| Adjacent table alone | 44.67% | 43.75% |
| Adjacent isolated continuous | 48.14% | 43.75% |
| Adjacent isolated binary | 42.98% | 37.50% |
| Adjacent binary, matched contexts from F350 | 39.39% | 42.19% |

The primary result exceeded 22.05%, the 99th percentile after shuffling
labels 5,000 times. It beat both trained-on-displaced and initial controls
by at least 15 points on purity and exceeded chance in all eight groups.
The bag was **9.04 points higher** in purity. The initial continuous
control itself gave 44.54% purity and 54.69% nearest-word accuracy.
Repeated story context can carry considerable signal before training.

The table has organization of its own. Its other-bank score of 43.75%
compares with 9.38% for the initial table and 20.31% after displaced
training. Two sources of signal coexist. The current test cannot decide
how novel meanings are acquired. All words were selected by people
and may have appeared during pretraining.

## Reproduce

Use source `6422847c`, F350 and its dependencies, three Torch threads
and a fresh `OUT` directory. Run `make test preflight`, then
`make run verify`. We reproduced the natural and matched F350 results,
verified each neutral packet and checked repeated words against direct
projection. Complete replay and independent CPU scoring passed.
Data under `~/data/research/llm-fundamentals/exp_00351/`.
