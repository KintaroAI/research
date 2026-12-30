# F267 · Do nearby messages name the same animal?

**Complete · Negative** · [Plan](../tasks/00255-subword-animals.md)
· [Features](../dev/subword_animals.py) · [Galleries](../dev/subword_gallery.py)
· [Tests](../dev/test_subword_animals.py) · [Audit](../dev/audit267.py)
· Source `9b69821d` · `exp/00267`
· [Verified replay](/home/user/data/research/llm-fundamentals/exp_00267/replay/verified.json)

**The information was recoverable but its organization did not
support this search.** [F259 Vector](../00259-subword-slots/README.md)
unpacked all 1,536 animal and action labels correctly. Asked to find
a related animal in passive voice, with the noun in the other half
of the message, it got 776 of 3,072 choices right. That is 25.26%
against 25% chance. The 95% interval was 25.00–25.59%. The primary
40% target and positive lower bound on decoded gain both failed.

## One concrete lookup

The query “In the park Joe saw the cat.” and all four candidates
below unpacked exactly. The scores are cosines from centered
two-slot messages. Each sentence uses eight subword IDs.

| Candidate | Cosine |
|---|---:|
| A kitten was cuddled by Leo outside. | 0.0242 |
| A puppy was cuddled by Leo outside. | **0.0534** |
| A bunny was cuddled by Leo outside. | 0.0177 |
| A pony was cuddled by Leo outside. | 0.0412 |

There were no ties on the primary Vector search. The forward and
backward directions scored 25.33% and 25.20%. Across 768 decisions
per family, cats reached 2.21%, dogs 42.32%, rabbits 25.13% and
horses 31.38%. Removing each family in turn gave 33.64%, 33.46%,
33.42% and 33.33% among three options. Three of the 24 possible
mappings tied for first including the intended one.

## Matched frozen measurements

The animal column uses the primary changed-voice and changed-half
test. Actions use the equivalent position change. Joint requires
the right animal and action out of 16 across all frames. Themes
give four choices among food, sleep, art and gardening using different
vocabulary. Dense uses the uncompressed contextual half-means from
the [F258](../00258-subword-dense/README.md) language model. It has
no free decoder here. Prior is [F261](../00261-subword-prior/README.md)
Vector and Spread is the [F262](../00262-subword-bits/README.md)
three-byte model.

| View | Animal | Strict wins | Ties | Action | Joint | Theme | Animal retrieved and decoded |
|---|---:|---:|---:|---:|---:|---:|---:|
| Vector | 25.26% | 776 | 0 | 27.47% | 6.59% | 17.58% | 25.26% |
| Mean | 25.26% | 776 | 0 | 29.82% | 6.79% | 28.91% | 25.26% |
| Prior | 25.00% | 768 | 0 | 30.79% | 9.08% | 23.24% | 25.00% |
| Spread | 24.66% | 491 | 1070 | 28.12% | 6.10% | 30.27% | 3.42% |
| Dense | 37.47% | 1151 | 0 | 78.78% | 31.74% | 68.95% | — |

The next table separates voice and position over the whole animal
panel. The last four columns use only the primary slice. Word uses a
known marker position, input means all eight input embeddings, and
context means the model’s own two uncompressed contextual half-means.
For Dense the same reference appears in both tables.

| View | Active | Passive | Same half | Opposite half | Swapped slots | Word | Input | Context |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Vector | 25.18% | 26.12% | 26.51% | 24.79% | 24.84% | 25.00% | 18.62% | 24.90% |
| Mean | 25.34% | 24.71% | 24.76% | 25.29% | 23.27% | 37.50% | 23.37% | 24.93% |
| Prior | 31.30% | 28.52% | 35.07% | 24.74% | 23.57% | 37.50% | 32.36% | 23.96% |
| Spread | 24.58% | 24.68% | 24.71% | 24.56% | 26.90% | 37.50% | 27.90% | 22.53% |
| Dense | 38.72% | 40.19% | 43.00% | 35.90% | — | 62.50% | 47.75% | 37.47% |

On the primary search surface overlap and aligned IDs scored 25%,
character trigrams 25.09% and frequency 26.86%. Given the marker
position, target frequency reached 37.50%. Vector did not clear the
paired controls. The decoded joint advantage over choosing uniformly
was 0.26 points with a [0.00, 0.59] point interval. Boosting exact
text recovery alone seems unlikely to address this search failure.

The continuous messages all recovered both labels perfectly. Vector
had 1,536 distinct payloads and decoded 95.83% of the main sentences
exactly. Spread produced only 108 distinct messages, including one
used 209 times. It recovered 7.75% of animal labels and 8.46% of
action labels. Its text channel is a confound in any decoded search.
Dense contextual vectors show substantially more signal for action
and theme. This comparison changes both training and the readout.

## Scope and verification

All 1,792 strings round-tripped as eight ordinary IDs. No full
clause occurred literally in the open F146 training bytes. The
familiar words and frames repeat across comparisons. Both directions
and entire sets of queries for each of 16 name pairs stayed together
in 5,000 bootstrap resamples. The intervals describe variation over
names within these four families. They give little evidence about
other animals. Tied options split one vote.

All seven tests, the oracle and damaged controls, saved-message
replay, fresh feature extraction, independent CPU recount and both
shared suites passed. The initial audit command miscounted the cache
argument. The original audit function passed when called directly.
After correcting the argument count we repeated setup, inference,
verification and audit under `replay/`. Only the audit source hash
and its dependent setup hash changed. All scores and saved feature
hashes matched. No training or closed exam.

## Reproduce

Use the [Makefile](Makefile) with the archived F257–F259, F261 and
F262 inputs, the F146 cache and the PCI-ordered 3090. The original
environment used PyTorch 2.10.0+cu128, NumPy 2.4.2 and tokenizers 0.22.2.

```sh
export CUDA_VISIBLE_DEVICES=0 CACHE=/tmp/tinystories-f146
export OUT=$(mktemp -d)
make test preflight
```

Confirm the [setup gates](../tasks/00255-subword-animals.json).

```sh
make run verify
cmp "$OUT/scores.json" "$OUT/verified.json"
```

Test the open [F268](../00268-subword-holdout/README.md) story
windows next. Compare keys trained to predict later text with
equally trained controls receiving shuffled futures.
