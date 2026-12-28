# F00125 · Can a rolling loss check remove the timing failure?

**Complete · 28 December 2026** · Source `exp/00125` (`843bb84b`) · [Plan](../tasks/00113-rolling-loss.md) · [Training](../dev/rolling_loss.py) · [Reproduce](Makefile)

**Yes on these abrupt changes.** Rolling detected all six
mixtures after 17–23 passages. All six pairs passed the
predeclared learning, retention and live comparisons. Checking
the same statistic every 64 passages missed both Late arrivals.
None of four stories-only trajectories raised an alert on
either clock. Both clocks still made backups every 64 passages.

[Inspect the crossing and subsequent specialization](/home/user/data/research/llm-fundamentals/exp_00125/001_rolling/comparison.html) · [All measurements](/home/user/data/research/llm-fundamentals/exp_00125/001_rolling/summary.json)

## Change when to look

Each completed passage gives one loss on its last 96 targets.
Starting at passage 288, compare the last 32 losses to the
previous 256. Promote the most recent backup when their mean
exceeds the previous mean plus 15/16 of the previous sample
standard deviation. This is the unchanged [F123](../00123-notice-style/README.md)
Loss threshold. Only the decision interval changed. An alert
at 4,104 makes the backup from 4,096 available at 4,105.

Keep SG and GS, the earlier training orders of Shakespeare
and GPT stories, seed 2701. Use Early and Late in the same
order as F123. Fresh shuffles the 8,192 mixed rows together
and places them after 4,068 stories, preserving the two
source counts and the order of all other examples. Control
does the same shuffle with stories at those positions.
The final 4,108–4,140 rows after mixing are ordinary stories.

Each learner gets no source labels, announcements, replay
or test feedback. The closed exam stayed sealed. After the
alarm both copies predict, starting equally on each suffix
and reweighting after each observed character. Only the
predictor with lower loss on the complete 128-target passage
gets the update, AdamW at effective rate 0.0001.

## Detect, learn and retain

Delays count passages from the start of the mix. Final loss
and the change in Shakespeare loss during return use 506
open passages per style in bits per character. Lower is
better. The first two columns compare the clocks.

| Order | Mix | Loss delay | Rolling delay | Final story | Final Shakespeare | Change | Single change |
|---|---|---:|---:|---:|---:|---:|---:|
| SG | Early | 44 | 23 | 1.62987 | 2.43919 | −0.00020 | +0.29018 |
| SG | Late | missed | 20 | 1.63325 | 2.43895 | −0.00017 | +0.28581 |
| SG | Fresh | 28 | 18 | 1.62893 | 2.43788 | −0.00022 | +0.32038 |
| GS | Early | 44 | 20 | 1.60007 | 2.44693 | +0.00136 | +0.30383 |
| GS | Late | missed | 20 | 1.60659 | 2.44697 | +0.00101 | +0.30825 |
| GS | Fresh | 28 | 17 | 1.60279 | 2.44950 | −0.00032 | +0.32504 |

Four of six also passed with the slower clock. In Late
the snapshot had already trained on 12 mixed passages,
yet it went on to receive at most one more Shakespeare
update. In all six runs the moving learner took at least
2,036 of the 2,048 Shakespeare passages, including practice
before promotion. The update changed sides 3,089–3,169
times. Shakespeare cost 2.828–2.928 on the first 256 examples
and 2.444–2.482 on the last 256.

The permanent pair had a final Shakespeare cost of 2.441–2.454.
Rolling finished within 0.008 of Permanent on both styles
and cost 0.0097–0.0111 on final stories relative to Single.
It made 3,668,992–3,673,088 target forecasts versus 4,194,304
for Permanent, saving 12.43–12.52%. Single needed only
2,097,152. Each Rolling run made 3,785–3,817 scalar checks
and 64 or 65 backups. It still reserved 13,492,224 bytes of
weights and optimizer moments across two copies, excluding
transient allocations and tests. A forecast saving need
not produce the same wall-time saving.

## Limits and verification

The repeated checks reuse overlapping windows. Four quiet
controls cannot establish a general false alarm rate. These
are one seed's histories with previously familiar styles,
one main mix and a permutation. Test gradual arrival, first
contact and the effect of copying just a subset of weights.

Use `make run page verify OUT=/tmp/rolling-a` with the F123
archive. Repeat into a fresh folder and use
`make compare OUT=/tmp/rolling-a REPEAT=/tmp/rolling-b`.
Each run trains 14 CPU trajectories. The remaining references
come from F123. All 22 tests passed before and after.
[Independent checks](../dev/verify_rolling_loss.py) replayed
the crossings from Single, verified common histories, sampled
double precision predictions, retained weights, moments,
scores, costs and gates. Arrays, logical checkpoints and
the viewer matched across repeats. Offline Chromium checked
144 checkpoint views and 3,072 windows at each of six widths.

[Source hashes](/home/user/data/research/llm-fundamentals/exp_00125/source.sha256) · [216 results](/home/user/data/research/llm-fundamentals/exp_00125/results.sha256) · [Audit](/home/user/data/research/llm-fundamentals/exp_00125/full.log) · [Repeat](/home/user/data/research/llm-fundamentals/exp_00125/compare.log)
