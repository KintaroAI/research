# F311 · What do the averages hide?

**Complete · Five observations reproduced on the same examples**
· [Plan](../tasks/00299-subword-recheck.md)
· [Measures](../dev/subword_recheck.py)
· [Sources](../dev/recheck_archive.py)
· [Tests](../dev/test_subword_recheck.py) · [Audit](../dev/audit311.py)
· Sources `83f9ff2e`, `3934ea93` · `exp/00311`
· [Results](/home/user/data/research/llm-fundamentals/exp_00311/001_recheck/verified.json)

**Almost half the short phrases occur verbatim in training.**
A 12-byte code recovered 67.59% of all eight-subword phrases exactly
and 51.26% of those absent from training. Continuous Mean stayed
above 96% on the latter group. All five analyses were selected after
seeing the original data. This is a reproducibility check.

## How familiar were the test phrases?

For [F259](../00259-subword-slots/README.md) and
[F264](../00264-subword-rate/README.md), search all training
positions for the exact eight IDs. Count a separate hit if the
respective training schedule actually drew the full phrase.
Of 16,384 test windows, 7,637 occurred in the stream, including
2,626 sampled in F259 and 3,750 in F264. Count repeated rows.
Different documents can contain identical phrases.

| Reader | Bytes | Sampled exact | Present elsewhere exact | Absent exact | Absent tokens | Overall exact |
|---|---:|---:|---:|---:|---:|---:|
| Vector | 1,024 | 100% | 99.08% | 96.71% | 99.55% | 97.96% |
| Mean | 1,024 | 100% | 99.16% | 96.91% | 99.57% | 98.10% |
| G1 | 3 | 27.97% | 0.80% | 0.05% | 42.21% | 6.62% |
| G2 | 6 | 63.84% | 19.19% | 2.97% | 62.80% | 20.75% |
| G4 | 12 | 94.35% | 78.52% | 51.26% | 90.44% | 67.59% |

The same 8,747 absent windows appear in every comparison.
G1 had 1,084 exact wins, 1,049 on sampled phrases. Frequency,
difficulty and exposure covary. This split alone cannot establish
how much memorization caused the gap. No complete match appeared
in 2,048 F263 passages of 64 IDs, 512 F279 passages of 256, or
336 F290 excerpts of 16. Shorter fragments can still recur.

## Does a summary contain two halves?

Replace the first slot of each message with another story's first
slot. Compare the result with the donor's first half joined to the
recipient's second half, using the original texts or their intact
decodes. Compare 131,072 positions per row of this table.

| Model | Length | Match spliced originals | Match spliced decodes | Whole spliced decodes matched |
|---|---:|---:|---:|---:|
| [F263](../00263-subword-recursion/README.md) Mean | 64 | 128,819 | 130,842 | 1,835/2,048 |
| F263 Vector | 64 | 23,855 | 24,097 | 0/2,048 |
| [F279](../00279-subword-depth/README.md) Trained | 256 | 93,287 | 126,588 | 1/512 |

Mean follows the decoded splice in 99.82% of positions at 64.
Its causal first slot can only see the prefix. In 14,533, 1,726
and 13 equal-prefix comparisons at lengths 8, 16 and 32, it was
always byte-identical despite a changed suffix. No such examples
occurred at 64. This locality has an architectural explanation.

## Gains and regressions

* F279's 64-ID recovery improved on common tokens by 509 net
  correct answers. For IDs seen 1,000–9,999 times, 618 right
  answers broke and 98 were repaired, a fall from 80.62% to
  67.27%. With one 256-ID root, only 56/3,896 survived.
  [F294](../00294-subword-reopen/README.md)'s extra quarter
  recovered 869/3,896.
* [F289 Both](../00289-subword-preserve/README.md) improved
  overall readability of old messages, fixing 241 imperfect
  passages while breaking 92 of 1,023 previously perfect ones.

## Related words and literal codes

| Pair | Both | Neutral “pet” | Scrambled | Both with exact return | Synopsis paired marker count |
|---|---:|---:|---:|---:|---:|
| Cat and kitten | 42 | 16 | 35 | 41 | 14 |
| Dog and puppy | 28 | 25 | 29 | 24 | 98 |
| Rabbit and bunny | 44 | 26 | 43 | 41 | 41 |
| Horse and pony | 53 | 29 | 51 | 44 | 0 |

Each row has 84 [F303](../00303-subword-samepacket/README.md)
queries with four choices. The last column counts paired marker IDs
in [F281](../00281-subword-matched/README.md) passages and synopses,
once per direction per training row. IDs can occur within larger
words. The best pair had zero direct co-occurrences in those pairs.
Other training exposures, spellings and indirect cues remain possible.

For [F306](../00306-subword-symbols/README.md) Synopsis 48 bytes,
only 12/336 queries shared any field with the correct answer.
Counting equal symbols got those 12 right. Another 21 matched
only incorrect candidates. On 303 queries no field matched any
candidate and a four-way tie earned 75.75 credits. Total 26.12%.
Removing equal terms from cosine changed zero choices.

## Reproduce

Use the pinned [CPU inputs](Makefile). Seven tests, independent
search and score recounts, saved membership replay and both shared
suites passed. The first audit launcher counted one argument twice.
Kept the attempt, fixed its argument count, repeated admission and
recomputed everything. Only the setup digest changed in the final
result. No neural calls. The closed exam stayed sealed.

```sh
export OUT=$(mktemp -d)
make test preflight
```

Check [requirements](../tasks/00299-subword-recheck.json), then run

```sh
make run verify
cmp "$OUT/scores.json" "$OUT/verified.json"
```
