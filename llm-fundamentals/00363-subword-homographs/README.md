# F363 · Two meanings, one spelling

**Passed for noun meanings. The context alone explains much of the result.**

[Browse the examples](/home/user/data/research/llm-fundamentals/exp_00363/001_homographs/examples.html)
· [Results](/home/user/data/research/llm-fundamentals/exp_00363/001_homographs/verified.json)
· [Plan](../tasks/00351-subword-homographs.md)
· [Requirements](../tasks/00351-subword-homographs.json)
· [Sources](../dev/sense_panel.py) · [Labels](../dev/sense_labels.py)
· [Experiment](../dev/subword_homographs.py) · [Scoring](../dev/sense_probe.py)
· [Page](../dev/sense_examples.py) · [Tests](../dev/test_subword_homographs.py)
· [Audit](../dev/audit363.py)

Paired found the same meaning in **94 of 128** two-choice searches
using the full passage. A bag of subword IDs gave 78 and the
spelling alone tied every time. All three passages in each query
used exactly the same noun.

Replacing the noun with “turn” everywhere still gave **89 of 128**.
The original spelling contributed six wins and cost one compared
with that replacement. Subtracting the two readings, which helped
in [F358](../00358-subword-actions/README.md) across different
words, scored 80 here. The evidence supports grouping passages
about related situations. It leaves open how much the model knows
about the specific use of the word itself. A stricter follow-up could
keep both competing topics in each passage and vary which clue
applies to the marked word.

## Try a query

In the first set, a gift box has a **bow** on top. One candidate
describes something pink with a **bow** at the waist. The other
describes a toy **bow** and arrow. Cosine similarity with the gift
passage was .019 for the waist and −.004 for the toy. Paired
picked the waist example. Replacing all three occurrences with “turn”
gave .004 and .008 and sent the search to the toy. Most answers
stayed the same under replacement. The [offline page](/home/user/data/research/llm-fundamentals/exp_00363/001_homographs/examples.html)
shows every query, candidate, assigned reading and four predictions.

| Noun | Uses | Full key | Replaced | Difference |
|---|---|---:|---:|---:|
| bow | Ribbon or weapon | 13 | 11 | 11 |
| wave | Water or greeting | 8 | 8 | 9 |
| match | Contest or fire starter | 10 | 9 | 15 |
| trunk | Tree or elephant | 13 | 14 | 10 |
| club | Group or hitting implement | 12 | 12 | 10 |
| line | Queue or drawn mark | 11 | 11 | 11 |
| crane | Bird or machine | 14 | 12 | 6 |
| spring | Season or mechanical part | 13 | 12 | 8 |

Each count is out of 16. The full key cleared 62.5% overall,
55% both ways and six words above chance. It beat the strongest
specified control, the bag, by 12.5 points against the required
five. Seven nouns beat chance and “wave” tied. Swapping one side's
labels as a block for each word gave a one-sided probability
of 2/256 under that null. This tests against random correspondence.
The gap over a specific control is a point estimate.

Paired's **stored message** gave 48.4% for noun senses. Its
difference vector improved to 65.6%, only 4.69 points over
the bag. The Paired **key** difference fell 10.94 points below
the original full key. Neither met the registered difference test.

## Distinguish grammatical roles separately

The Role panel asked whether brush, dance, dress, drink, fly,
plant, run and watch were nouns or verbs. Paired keys gave 67
of 128, near chance. The preceding ID alone gave 107. This is
an intentionally easy shortcut. Candidate selection favored noun
uses after determiners and verb uses after words like “to” or
“could”. The local grammatical cue is visible to every model.
No method passed the Role comparison against that shortcut.

## How the controls work

Reopen the [F332](../00332-subword-align/README.md) models. Copy
learned reconstruction. Paired also matched neighboring passages.
Unpaired displaced one side by a block. All models were frozen.
Use the stored 512-coordinate message or its 128-coordinate
search projection. Natural reads the 16 original IDs. Context
uses the replacement. Change subtracts the Context vector from
the Natural vector for the same example. All three models restored
all 256 originals and all 256 replacements exactly.

Build four sets per word. Each side of a set holds one independent
passage per use. Each passage chooses the closest of the two across
from it. A query cannot share a content stem with either choice under
the [F268](../00268-subword-holdout/README.md) filter. Function words,
punctuation, partial subwords and related topics can still match.
Center within all 16 passages of one spelling before cosine search.
That needs a collection of examples at evaluation time. The marker
and its replacement both vanish from centered binary token bags.
The Previous baseline uses a centered one-hot vector for the ID
just before the marker.

Percentages show overall accuracy and then each search direction.
A tie earns half credit. The word columns count words above chance.
The p columns show the exact one-sided word-swap probabilities
rounded to three decimals. Only the full Paired key on noun senses determines
the primary outcome. Other comparisons are diagnostic.

| Reading | Sense, all / A to B / B to A | Words | p | Role, all / A to B / B to A | Words | p |
|---|---:|---:|---:|---:|---:|---:|
| Marker | 50.0 / 50.0 / 50.0 | 0 | 1.000 | 50.0 / 50.0 / 50.0 | 0 | 1.000 |
| Previous | 57.4 / 57.0 / 57.8 | 5 | 0.102 | 83.6 / 84.4 / 82.8 | 8 | 0.004 |
| Bag Natural | 60.9 / 58.6 / 63.3 | 6 | 0.016 | 62.9 / 62.5 / 63.3 | 6 | 0.031 |
| Bag Context | 60.9 / 58.6 / 63.3 | 6 | 0.016 | 62.9 / 62.5 / 63.3 | 6 | 0.031 |
| Copy Message Natural | 47.7 / 46.9 / 48.4 | 2 | 0.672 | 61.7 / 64.1 / 59.4 | 7 | 0.039 |
| Copy Message Context | 48.4 / 48.4 / 48.4 | 2 | 0.609 | 62.5 / 64.1 / 60.9 | 7 | 0.023 |
| Copy Message Change | 55.5 / 57.8 / 53.1 | 6 | 0.246 | 73.4 / 71.9 / 75.0 | 7 | 0.008 |
| Unpaired Message Natural | 49.2 / 48.4 / 50.0 | 2 | 0.594 | 61.7 / 64.1 / 59.4 | 7 | 0.039 |
| Unpaired Message Context | 48.4 / 48.4 / 48.4 | 2 | 0.641 | 62.5 / 64.1 / 60.9 | 7 | 0.023 |
| Unpaired Message Change | 57.0 / 57.8 / 56.2 | 6 | 0.223 | 76.6 / 75.0 / 78.1 | 8 | 0.004 |
| Paired Message Natural | 48.4 / 48.4 / 48.4 | 2 | 0.625 | 64.8 / 65.6 / 64.1 | 7 | 0.023 |
| Paired Message Context | 49.2 / 48.4 / 50.0 | 2 | 0.578 | 64.8 / 65.6 / 64.1 | 7 | 0.023 |
| Paired Message Change | 65.6 / 70.3 / 60.9 | 7 | 0.027 | 65.6 / 71.9 / 59.4 | 6 | 0.031 |
| Copy Key Natural | 49.2 / 50.0 / 48.4 | 4 | 0.605 | 60.2 / 59.4 / 60.9 | 5 | 0.094 |
| Copy Key Context | 50.0 / 48.4 / 51.6 | 4 | 0.555 | 59.4 / 57.8 / 60.9 | 6 | 0.098 |
| Copy Key Change | 57.8 / 57.8 / 57.8 | 5 | 0.176 | 64.1 / 64.1 / 64.1 | 6 | 0.016 |
| Unpaired Key Natural | 47.7 / 43.8 / 51.6 | 2 | 0.664 | 63.3 / 59.4 / 67.2 | 6 | 0.070 |
| Unpaired Key Context | 46.9 / 42.2 / 51.6 | 2 | 0.699 | 64.1 / 59.4 / 68.8 | 6 | 0.051 |
| Unpaired Key Change | 56.2 / 56.2 / 56.2 | 6 | 0.164 | 68.8 / 67.2 / 70.3 | 6 | 0.016 |
| Paired Key Natural | 73.4 / 78.1 / 68.8 | 7 | 0.008 | 52.3 / 53.1 / 51.6 | 3 | 0.328 |
| Paired Key Context | 69.5 / 71.9 / 67.2 | 7 | 0.008 | 50.0 / 50.0 / 50.0 | 3 | 0.578 |
| Paired Key Change | 62.5 / 65.6 / 59.4 | 6 | 0.039 | 54.7 / 56.2 / 53.1 | 4 | 0.270 |

## Selection limits and verification

The markers were familiar to the models. The evaluation reused
the F358 open source region in TinyStories shards 43–45 and excluded
its selected documents. All 256 documents are distinct, with no
canonical duplicates in the other 47 shards. No exact 16-ID
original or replacement recurred among F358 inputs or in the F257,
F314 Eight and F327/F332 training sequences checked.

The cue lists and sampling order were fixed in `c6d08591`. I
reviewed 1,050 candidate snippets in order within their pools and
marked 603 eligible. These are single-reviewer judgments by a
language model, without independent human annotation. I used the
visible passage alone and rejected ambiguous cases, including noun
modifiers such as “ring sound”. Only three accepted sound uses
of “ring” omitted “heard”, too few for four disjoint sets. “Ball” had only six unambiguous dance
uses in its pool. “Spring” was the first eligible reserve.
The [decisions](../dev/sense_labels.py) were committed in
`37f89080` before inference. Cue lists, labels and answers were
kept out of the encoder and similarity calculation. The test
measures a small set of curated contrasts in one domain.

The first preflight caught 829 differences in 196,608 FP16 key
coordinates when reproducing F358 in a smaller projection batch.
Padding with zeros to the original 52,224-row projection size
restored exact agreement. Qualification confirmed all F358 natural
vectors and reads, input order invariance, ties, label flips,
known and damaged controls and all recovery floors. Eight tests
passed. Replay matched every saved array and the score file. A
separate CPU recount checked source positions, exclusions, key
projections, 44 comparisons and verdicts. Offline Chromium checks
confirmed all 256 displayed passages and the totals from 1,024
displayed choices at desktop and mobile widths.

Use source `6516bf1c`, the [Makefile](Makefile), F358 dependencies
and open shards. Inference used a 3090 capped at 10% of its device
memory. No training or closed exam. The original data and logs are
in `~/data/research/llm-fundamentals/exp_00363/`.

```sh
export OUT=$(mktemp -d)
make test pool prepare preflight
# Check setup.json against the requirements and admit before scoring.
make run verify
cmp "$OUT/scores.json" "$OUT/verified.json"
```
