# F273 · Does predicting the next story fragment create useful neighbors?

**Complete · Forecast passed, transfer failed** · [Plan](../tasks/00261-subword-future.md)
· [Training](../dev/subword_future.py) · [Scoring](../dev/future_probe.py)
· [Tests](../dev/test_subword_future.py) · [CPU audit](../dev/audit273.py)
· Source `a106e82f` · `exp/00273`
· [Verified measurements](/home/user/data/research/llm-fundamentals/exp_00273/001_future/verified.json)

**Future picked the next eight subwords from four alternatives
56.92% of the time.** The shuffled control scored 24.99%.
This skill did not improve animal-family search. Future and the
original message both reached 25.59% against 25% chance.

## Match the real continuation

Freeze [F259 Vector](../00259-subword-slots/README.md) as the writer
and reader. As in [F265](../00265-subword-consequence/README.md),
train a 512→512→512 map to predict the two slots of a subsequent
observation. Here ordinary text supplies the next eight IDs.
Future receives its actual next fragment, Shift gets the same
targets rotated by one position in each randomized batch. Ten
target packets coincided by chance in 4,194,304 examples.

Use 16,384 AdamW updates per map on the same training locations,
256 inputs per update and seed 2731. Exclude newline crossings.
Full 16-ID runs do not recur between held-out and training rows.
The two maps shared about 213 seconds on a 3090 also running F272.
Neither role labels nor retrieval examples enter this fit.

For each held-out input find its actual continuation by lowest
squared distance to the predicted message. There are 2,048 groups
of four, each answer correct once. The last column excludes the
cases where current and next fragments share an ID, leaving 2,950.
Each source in a group can still have helpful syntax or punctuation.

| Prediction | Four-way | Mean squared error | No shared ID |
|---|---:|---:|---:|
| Training mean | 25.00% | 0.002291 | 26.68% |
| Unit-normalized mean | 25.00% | 0.002789 | 26.78% |
| Raw copy | 25.49% | 0.004567 | 20.88% |
| Shift | 24.99% | 0.002789 | 26.81% |
| Future | **56.92%** | 0.002600 | **58.10%** |

Future had 4,663 strict wins and no ties. Its 95% interval was
56.02–57.82%. The paired gain over Shift was 31.93 points
[31.02, 32.84]. It reduced error relative to the normalized
mean by 0.000188 [0.000182, 0.000195]. The unrestricted training
mean still had lower squared error. It can shrink both slots,
while the trained maps have to emit unit vectors. The registered
forecast checks passed.

## Use that prediction as a search key

Map each current message independently and use centered cosine.
No future enters the search. A cached key adds 1,024 bytes or can
be computed on demand. Open the original detail at the winning
address. On [F269](../00269-subword-natural/README.md) all original
animal markers survive the reader. Selection and joint decoded
success are therefore identical.

| Key | Natural | Stricter subset | Fixed context | Neutral | Pooled first |
|---|---:|---:|---:|---:|---:|
| Raw | 25.59% | 23.75% | 23.00% | 25.78% | 23.44% |
| Shift | 20.90% | 18.13% | 19.43% | 25.20% | 19.73% |
| Future | 25.59% | 22.81% | 26.46% | 24.02% | 26.17% |

Future scored 24.22% forward and 26.95% backward. Its full
interval was 21.88–29.49%. Paired gains in points were 0.00
[−5.27, 5.27] against Raw and 4.69 [−0.78, 10.16] against Shift.
Neither passed. The joint gain over uniform was only 0.59 points
and the lower bound was negative. It also failed to establish a
gain over the original isolated target, input or contextual views.

| Key | Designed animal | Action | Both of 16 | Theme | Same-order role | Opposite-order role |
|---|---:|---:|---:|---:|---:|---:|
| Raw | 25.26% | 27.47% | 6.84% | 17.58% | 100% | 0% |
| Shift | 22.40% | 26.37% | 6.05% | 22.66% | 99.83% | 1.00% |
| Future | 24.97% | 26.82% | 5.66% | 23.63% | 90.77% | 35.51% |

The [F260](../00260-subword-events/README.md) opposite-order role
score improved but remained below chance. The other diagnostics
reuse [F267](../00267-subword-animals/README.md). This is a small
set of repeated open probes. The resampling units were whole
four-way groups for forecasting, whole episodes for natural animal
search and the original name or actor pairs for designed panels.
Groups may draw from the same story.

### A collapse that counting keys misses

All representations had 8,113 distinct packets among 8,192
forecast inputs and the same largest share, 0.22%. Centered
variance fell from 1.173 for Raw to 0.135 for Future and **0.0000066**
for Shift. The corresponding effective ranks were 92.28, 12.29
and 20.06. Centering can amplify tiny residuals of a nearly
constant prediction. Count variance along with rank and collisions.

## Reproduce

Use the [Makefile](Makefile) with archived F257, F259, F260,
F267 replay and F269, the open F146 cache, PyTorch 2.10.0+cu128
and NumPy 2.4.2. Seven tests, setup, both shared suites, replay
of the training writer bytes and held-out keys from fresh weights,
and independent CPU recount passed. The closed exam stayed sealed.

```sh
export CUDA_VISIBLE_DEVICES=0 CACHE=/tmp/tinystories-f146
export OUT=$(mktemp -d)
make test preflight
```

Check the [registered gates](../tasks/00261-subword-future.json).

```sh
make run verify
cmp "$OUT/scores.json" "$OUT/verified.json"
```

Next, use the same adjacent observations with a direct contrastive
objective. Test whether learning which spans belong together transfers
better than matching every coordinate of a highly uncertain future.
