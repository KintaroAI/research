# F331 · Do the learned addresses transfer?

**Complete · Passed transfer criteria** · [Plan](../tasks/00319-subword-neighborhood.md) · [Requirements](../tasks/00319-subword-neighborhood.json) · [Code](../dev/subword_neighborhood.py) · [Probes](../dev/neighborhood_probe.py) · [Tests](../dev/test_subword_neighborhood.py) · [Audit](../dev/audit331.py)

**Yes, on 32 fresh words.** The frozen [F326](../00326-subword-lexicon/README.md)
symbol sets had **35.94%** related neighbors in the nearest ten among
372 eligible excerpts. The [F312](../00312-subword-widerate/README.md)
dictionary gave **45.77%** using vector similarity between its entries.
Identical entries in corresponding fields gave only 19.82%. A small
discrete address can therefore use either literal matches or geometry.
They give different results, and the two encoders were trained differently.

## One natural excerpt at a time

Use the 768 [F328](../00328-subword-fresh/README.md) excerpts, one per
story. Match different words of the same human-defined group. Each
query has 8 local alternatives or a pool of 372 passages across galleries.
Never retrieve the query word. Preserve each choice set when replacing
the noun with “thing”. Fractional credit covers tied ranks.

| Frozen method | In eight | Edited | Related in top ten | Edited |
|---|---:|---:|---:|---:|
| Uniform | 12.50% | 12.50% | 9.68% | 9.68% |
| Co-occurrence counts | 27.21% | 16.80% | 28.28% | 17.08% |
| Initial set | 13.22% | 15.59% | 10.65% | 10.97% |
| Rotated training pairs | 12.31% | 14.57% | 9.41% | 10.00% |
| **Adjacent set · 18 bytes** | **35.27%** | 16.08% | **35.94%** | 16.63% |
| Adjacent full scores | 35.42% | 18.36% | 37.08% | 16.12% |
| Synopsis full vector | 37.11% | 15.89% | 42.64% | 16.69% |
| Synopsis exact fields · 48 bytes | 15.45% | 12.60% | 19.82% | 12.41% |
| **Synopsis geometry · 48 bytes** | **41.41%** | 16.15% | **45.77%** | 17.31% |

The primary literal score in eight choices was 35.27% [32.31, 38.24].
It gained 8.06 percentage points [3.66, 12.14] against counts and
19.19 [15.67, 22.73] against its own edited control. Each of the
other paired lower bounds was positive. Use 5,000 paired resamples
of complete galleries within orientation. Each intact packet was unique
and 457 of 512 symbols appeared. Matched vector geometry reached 41.41%
[36.85, 46.09]. Pooled numbers are descriptive for a shared pool.

| Top-ten precision by group | Literal sets | Dictionary geometry |
|---|---:|---:|
| Wild animals | 51.09% | 59.79% |
| Fruit | 23.96% | 49.79% |
| Plants | 12.42% | 19.37% |
| Body parts | 37.50% | 43.33% |
| Containers | 14.41% | 32.60% |
| Water | 48.61% | 63.65% |
| Royalty | 83.60% | 69.90% |
| Toys | 15.91% | 27.71% |

## Averaging across stories

Use the known word identities to average 12 binary sets or unit vectors
per word per position. In the other position find the three closest
**different** words among 31. Exactly three belong to the same group.
This is an additional label-informed probe. It changes both inputs and
choices. Chance is 9.68%. The averages recovered 60.42% related words for
Adjacent, 60.94% for Fit, 15.10% for Initial and 6.25% after rotating
training pairs. Replacing every noun still gave 37.50% for Adjacent
and 41.67% for Fit. Repeated contexts carry information of their own.

Examples from position four to position eleven, chosen to show both outcomes.

| Query | Nearest three by set average | Nearest three by dictionary average |
|---|---|---|
| princess | prince, king, queen | prince, king, queen |
| river | pond, lake, ocean | lake, pond, ocean |
| leg | arm, foot, hand | arm, foot, hand |
| lion | monkey, tiger, banana | elephant, monkey, queen |
| apple | bag, basket, foot | peach, basket, bag |
| tree | tiger, hand, leg | hand, arm, banana |

Words can describe the same object class or appear together in a story.
For example, apples can appear inside bags and baskets. Group membership
is only one notion of relatedness. This test cannot identify the responsible
feature in any one case. All models previously saw TinyStories. None were
trained on the labels. No new training or closed exam.

## Reproduction

The set uses 16 sorted nine-bit IDs with an intersection count. The
dictionary uses 32 twelve-bit IDs plus shared tables of 32 × 4,096 × 16
half-precision coordinates (4 MiB). Both require their own encoder.
The address costs exclude original text, model parameters and any
details needed for reconstruction. This was a frozen quality comparison.

Code `7e60c4fc` · `exp/00331` · [Verified scores](/home/user/data/research/llm-fundamentals/exp_00331/001_neighborhood/verified.json).
Use the F310 GPU (3090), F326 CPU settings, default data archives and a
fresh OUT. All 3,072 old addresses reproduced byte for byte before scoring.
Three unit tests, the full suites, exact replay and independent CPU decoding
and recount passed. The geometric and literal scores used the same bytes.

```sh
export OUT=$(mktemp -d)
make test preflight
# Check setup.json against the requirements and admit before running.
make run verify
cmp "$OUT/scores.json" "$OUT/verified.json"
```
