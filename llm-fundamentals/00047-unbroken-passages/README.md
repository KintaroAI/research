# F00047 · Unbroken passages

**Complete · 2026-12-27** · [Plan](../tasks/00034-unbroken-passages.md) · [Experiment](../dev/unbroken.py) · [Makefile](Makefile)

**Artificial cuts changed the decision.** Keeping the text in order raised
the old neural bank's advantage over counts from about 0.001 to 0.024 bits
per character on long visits. This met both thresholds. Even on ordered
text the lead was small when the source changed often.

[See the cuts and the losses](/home/user/data/research/llm-fundamentals/exp_00047/comparison.html) · [Summary](/home/user/data/research/llm-fundamentals/exp_00047/summary.json)

## Change one type of cut at a time

[F00046](../00046-endings-in-context/README.md) compares two memories from
[F00042](../00042-small-networks/README.md). Both systems have access to the
final bank of 20,000 predictors. Pair keeps an extra neural snapshot saved
after learning Shakespeare. Hybrid uses cumulative four-character counts
instead. Both use a causal mixture based on earlier errors alone. Each
neural predictor sees eight characters. Keep all models and settings fixed.

1. **Both** repeats F00046. Within each source, shuffle chunks of 128 characters
   and take visits in random order. Along with true source switches this
   creates two kinds of artificial cuts.
2. **Chunks** keeps the chunk shuffle and consumes each source from start to
   end, picking up where it left off whenever the source returns.
3. **Ordered** also restores each probe's original chunk order.

The source at each time step and the number of occurrences of each character
per source stay fixed across conditions. The identity
of the target at a particular position can change. We give the first eight
characters as context and then score all 131,064 targets. Tests include
131 real switches at visit scale 512 and 1,011 at scale 64. Neither learner
gets a boundary marker or a reset. S means Shakespeare first and G means
GPT-4 TinyStories first. The two starts mirror the source schedule.

## All predictions count

Lower bits per character are better. Margin is Hybrid minus Pair. A positive
value favors Pair. Cut share counts targets whose eight inputs plus answer
span a cut. The last two columns partition the overall margin by summing the
loss difference on each group and dividing by **all** targets.

| Scale | Start | Order | Cut share | Pair | Hybrid | Margin | Intact | At cuts |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 512 | S | Both | 7.79% | 2.17793 | 2.17925 | +0.00132 | +0.02758 | -0.02625 |
| 512 | S | Chunks | 7.00% | 2.16136 | 2.16320 | +0.00184 | +0.02670 | -0.02486 |
| 512 | S | Ordered | 0.80% | 2.00088 | 2.02449 | +0.02361 | +0.02796 | -0.00435 |
| 512 | G | Both | 7.79% | 2.18126 | 2.18199 | +0.00073 | +0.02750 | -0.02677 |
| 512 | G | Chunks | 7.00% | 2.15864 | 2.16223 | +0.00360 | +0.02712 | -0.02352 |
| 512 | G | Ordered | 0.80% | 2.00000 | 2.02435 | +0.02435 | +0.02779 | -0.00344 |
| 64 | S | Both | 18.01% | 2.45541 | 2.41058 | -0.04483 | +0.02427 | -0.06910 |
| 64 | S | Chunks | 12.04% | 2.30077 | 2.27740 | -0.02337 | +0.02420 | -0.04757 |
| 64 | S | Ordered | 6.17% | 2.14433 | 2.14941 | +0.00508 | +0.02678 | -0.02170 |
| 64 | G | Both | 18.01% | 2.45331 | 2.41233 | -0.04097 | +0.02361 | -0.06458 |
| 64 | G | Chunks | 12.04% | 2.30119 | 2.28044 | -0.02074 | +0.02635 | -0.04709 |
| 64 | G | Ordered | 6.17% | 2.14663 | 2.14858 | +0.00195 | +0.02591 | -0.02396 |

Removing visit cuts alone raised the long margins by 0.00052 and 0.00287.
Restoring chunk order added 0.02177 and 0.02076. Both total increases
exceeded 0.015, and both resulting margins exceeded 0.02. At the short
scale, cuts cost enough to make Hybrid win under both shuffle conditions.
Ordered shifted the lead to Pair by only 0.00508 and 0.00195. These stress
tests were outside the long criterion.

## Interpretation and limits

Cumulative counts were competitive on small discontinuous samples. Long
continuous passages made the extra snapshot more useful. We retained the
original negative F00046 decision on the shuffled task. A practical learner
should distinguish coherent inputs from damaged context. It should also
face a count model able to use all eight characters when they are informative.

All conditions share the same source material. The question came from a
post-hoc inspection of F00046. Native story joins and the fixed preprocessing
of the open probes remain. Changing the cuts also changes which early
characters each model sees, and hence its future mixture weights. These
results cannot separate immediate context quality from those downstream
changes. Pair assumes a known training boundary. Both methods stay frozen.

## Verification

Use `make test run verify page OUT=/tmp/unbroken47` with the archived
dependencies. All 29 tests passed. The complete CPU rerun matched every
saved array and summary. We recomputed all four F00046 streams, including
their input bytes, scores, probabilities, group assignments and switches.
For the other eight streams, we checked the original character counts per
source, the exact schedule and two constructions of the windows at cuts.
The first verification flagged a source hash change while the viewer command
was being added. A new run from an empty folder and verification with the
final script reproduced all numerical results.
