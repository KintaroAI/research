# F279 · How much text survives five successive merges?

**Complete · Below target** · [Plan](../tasks/00267-subword-depth.md)
· [Model](../dev/subword_depth.py) · [Tests](../dev/test_subword_depth.py)
· [Audit](../dev/audit279.py) · Source `20b79936` · `exp/00279`
· [Results](/home/user/data/research/llm-fundamentals/exp_00279/001_depth/verified.json)

**The same Transformer learned two more levels while retaining its
old 64-ID accuracy.** One root could restore 71.24% of 256 subwords.
That beat keeping either half and guessing the rest by 21.48 points.
It missed the 90% target and recovered **zero of 512** passages intact.

## How much to keep

Each row starts from a different level of the same tree on the same
512 passages. Only those packets are available. Each holds two 256-wide
FP16 vectors, 1,024 bytes. Eight subwords make a leaf, then each pair
of packets becomes another packet. Lower levels must be generated on
the way back down. Copied has the original [F263 Mean](../00263-subword-recursion/README.md)
weights with two extra depth embeddings copied from its highest level.
Trained continued those weights for 60,000 updates. Exact span refers
to all IDs within *one* packet. Whole refers to the complete passage.

| IDs per packet | Packets | Copied ID | Trained ID | Bits per ID | Exact leaf | Exact span | Whole |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 32 | 99.33% | 98.99% | 0.140 | 92.85% | 92.85% | 21.68% |
| 16 | 16 | 99.30% | 98.97% | 0.145 | 92.73% | 86.60% | 21.29% |
| 32 | 8 | 99.23% | 98.91% | 0.158 | 92.40% | 76.34% | 19.73% |
| 64 | 4 | 98.32% | 98.31% | 0.223 | 88.81% | 48.97% | 8.79% |
| 128 | 2 | 1.57% | 92.46% | 0.601 | 58.49% | 2/1,024 | 0 |
| 256 | 1 | 1.04% | 71.24% | 1.980 | 13.94% | 0/512 | 0 |

At 64 the paired difference was −0.008 points, 95% interval −0.085
to +0.068. At 256 the gain over Copied was 70.20 points [69.75,
70.65]. The gap to four Copied packets was −27.08 points [−27.46,
−26.70]. The strongest single-subtree shortcut saved one trained
128-ID half and filled the rest with the most frequent ID. It
reached 49.77%, averaged over which half was saved. The root's
paired lead was 21.48 points [21.11, 21.82]. Intervals resample
complete 256-ID passages 5,000 times.

## What disappeared

| IDs | Frequent 100 | Remaining IDs | Wrong packet | Replace left slot | Replace right slot |
|---:|---:|---:|---:|---:|---:|
| 8 | 100.00% | 97.10% | 1.48% | 49.51% | 50.21% |
| 16 | 99.99% | 97.06% | 1.48% | 50.22% | 50.23% |
| 32 | 99.98% | 96.91% | 1.48% | 50.17% | 50.22% |
| 64 | 99.93% | 95.30% | 1.48% | 49.90% | 49.87% |
| 128 | 99.03% | 80.22% | 1.49% | 46.79% | 47.02% |
| 256 | 87.62% | 40.71% | 1.62% | 36.32% | 36.47% |

The 100 most frequent training IDs occupy 85,317 of the 131,072
test positions. All 512 roots differed. All four quarters reached
71.04–71.60% on average, though individual positions ranged from
37.89% to 83.79%. Recovered messages after successive expansions
from 256 had mean cosine 0.965, 0.823, 0.609, 0.390 and 0.414
against the originals. High first-step similarity can coexist
with large cumulative text errors.

This spends double the bytes of 256 uint16 IDs, or more than double
the tightly packed 448 bytes. Bits per ID in the first table measures
decoder uncertainty. There was no additional error-correction file.
The useful next test is whether uncertainty predicts where fetching
a retained branch will help most.

## Reproduce

Use [Makefile](Makefile), F257 and F263, PyTorch 2.10.0+cu128 and
NumPy 2.4.2. On a shared 3090 the fit took 2,243 s. Each update
sampled eight 256-ID starts. Both longer losses used all rows.
Each shorter loss used two distinct rows. The single model also
practiced matching child packets. One start, open examples that
can cross story boundaries, closed exam sealed.

```sh
export OUT=$(mktemp -d) CUDA_VISIBLE_DEVICES=0
make test preflight
```

Check the [requirements](../tasks/00267-subword-depth.json).
The same-device F263 baseline replayed exactly. Among 512 overlapping
64-ID rows, all packet bytestrings differed from the original 4090
archive and 77 of 32,768 choices changed. Accuracy was 98.33%
versus 98.34%.

```sh
make run verify
cmp "$OUT/scores.json" "$OUT/verified.json"
```

Seven tests, both shared suites, fresh weight and packet replay,
the second cost reduction and independent CPU recount passed.
