# F269 · Finding related words in different stories

**Complete · Negative** · [Plan](../tasks/00257-subword-natural.md)
· [Scoring](../dev/natural_gallery.py) · [Frozen features](../dev/subword_natural.py)
· [Tests](../dev/test_subword_natural.py) · [CPU recount](../dev/audit269.py)
· Source `0b048e63` · `exp/00269`
· [Verified scores](/home/user/data/research/llm-fundamentals/exp_00269/001_natural/verified.json)

**Vector could unpack every animal but could not reliably find a
related word in a different story.** It won 131 of 512 four-way
searches with no ties. That is 25.59%, with a 95% interval of
21.68–29.49% against 25% chance. The gain in correct retrieval
followed by correct decoding was 0.59 points over random selection
[−3.32, +4.49]. Neither result passed the preregistered screen.

In the first gallery “as the clever cat who could twist and”
found “Lily was heartbroken and missed her kitten very”. In the
reverse direction “his mom walked away from the puppy carefully”
picked “stayed with the rabbit for a few days”. The decoded words
were accurate even when the selected answer was wrong.

## No evidence of reliable cross-word organization

Use [F268](../00268-subword-holdout/README.md) open stories.
Each episode has four words per side in opposite positions,
all in separate stories. A contains cat, dog, rabbit, horse and
B contains kitten, puppy, bunny, pony. Search both ways. The
40-episode subset was fixed by reading the text before scoring.
It overlaps the full 64 episodes. It excludes cases such as fake
animals and possible pictures, retaining 20 episodes per orientation.

| Message | Full | Strict subset | A to B | B to A | Strict wins | Ties | Mapping rank | Direct marker | Distinct packets |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Vector | 25.59% | 23.75% | 25.78% | 25.39% | 131 | 0 | 10 | 100.00% | 512 |
| Mean | 25.98% | 26.25% | 24.61% | 27.34% | 133 | 0 | 6 | 100.00% | 512 |
| Prior | 25.98% | 25.00% | 26.17% | 25.78% | 133 | 0 | 4 | 100.00% | 512 |
| Spread | 26.56% | 26.56% | 25.78% | 27.34% | 136 | 0 | 4 | 7.81% | 511 |

Mapping rank compares all 24 possible assignments. Tied options
split one vote. For Vector the four families scored 25.00%, 28.13%,
30.47% and 18.75%, in table order from cat through horse. Even
99.02% exact full spans did not suffice. Compare the controlled
[F267](../00267-subword-animals/README.md) result of 25.26%.

| Message | A at 4 | A at 7 | Fixed context | Neutral | Pooled first | Pooled top five precision | Joint | Decoded |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Vector | 29.30% | 21.88% | 23.00% | 25.78% | 23.44% | 24.02% | 25.59% | 25.59% |
| Mean | 28.91% | 23.05% | 24.56% | 23.63% | 28.12% | 25.66% | 25.98% | 25.98% |
| Prior | 27.34% | 24.61% | 33.45% | 23.63% | 23.05% | 25.39% | 25.98% | 25.98% |
| Spread | 25.39% | 27.73% | 25.47% | 25.39% | 31.45% | 27.81% | 2.54% | 5.66% |

Fixed context changes only the candidate animal word within each
of the four candidate contexts. Neutral replaces both markers by
“pet”. Pooled search joins balanced eligible galleries without
shared content stems. Vector had at least 15 galleries and a median
of 30 per query. Joint credits only a correct family selection
and correct decoded animal. Decoded uses just the returned text.
For the continuous models these coincide. For Spread, joint improved
0.59 points over uniform choice but the decoded answer fell 0.05
points. Neither difference had a positive lower bound.

Vector's own input means and contextual half-means each scored
24.8%. Aligned IDs scored 24.66%, word-set overlap 25.20% and
character trigrams 24.76%. Feeding the evaluator-specified marker
alone to frequency matching scored 37.50%. [F258 Dense](../00258-subword-dense/README.md)
scored 62.50% with that position given, 30.3% with all input
embeddings averaged and 26.8% with contextual half-means. This
suggests testing which details should contribute to the key.
An isolated-word result uses only eight word forms and an oracle
position. Use it only as a diagnostic.

## Boundaries and verification

[F259](../00259-subword-slots/README.md) supplies Vector and Mean,
[F261](../00261-subword-prior/README.md) supplies Prior and
[F262](../00262-subword-bits/README.md) supplies Spread. Use only
the original serialized message with centered cosine and the frozen
decoder. The intervals resample complete episodes 5,000 times with
orientation fixed. They are conditional on four related word pairs
and this slice of open text. Story fragments remain imperfect
proxies for what the scene contains. All six local tests, fixed
weights, story and intervention gates, exact replay, CPU recount
and shared suites passed. No training or closed exam.

## Reproduce

Use the [Makefile](Makefile), archived inputs, PyTorch 2.10.0+cu128
and NumPy 2.4.2 on PCI device 0.

```sh
export CUDA_VISIBLE_DEVICES=0
export OUT=$(mktemp -d)
make test preflight
```

Check the [registered gates](../tasks/00257-subword-natural.json).

```sh
make run verify
cmp "$OUT/scores.json" "$OUT/verified.json"
```

Next, hold the detail fixed. Compare keys predicting real continuations
with keys receiving the same continuations assigned to other inputs.
