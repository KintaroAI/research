# F00123 · Can a story learner decide when to split?

**Complete · 28 December 2026** · Source `exp/00123` (`2d82efa0`) · [Plan](../tasks/00111-notice-style.md) · [Training](../dev/notice_style.py) · [Reproduce](Makefile)

**It depended on when we checked.** A jump in loss worked
twice and saved 12.5% of the forecasts of a permanent pair.
Moving the same mix 32 passages later made the detector miss
both times. Comparing the learner with its own recent copy
missed every change. Neither detector alerted in either
16,384-passage stories-only control.

[Step through the decisions and switches](/home/user/data/research/llm-fundamentals/exp_00123/001_notice/comparison.html) · [All scores](/home/user/data/research/llm-fundamentals/exp_00123/001_notice/summary.json)

## One change in the stream

Start from the two F111 Most histories, Shakespeare then GPT
stories (SG) or the opposite (GS). After 4,052 or 4,084 new
stories, insert [F122](../00122-natural-practice/README.md)'s
6,144 stories mixed with 2,048 unaltered Shakespeare passages,
then its 4,096 stories. Finish the unused 44 or 12 initial
stories for 16,384 updates. One seed, 2701. Both styles
appeared earlier. No replay, labels, boundary hints or
feedback from probes. The closed exam stayed sealed.

Every 64 passages **Loss** checked whether the last 32
suffix losses exceeded the preceding 256 by the margin
in the plan. **Progress** checked whether the practicing
learner beat the last temporary copy by over 0.03 bits per
character on those 32. After an alert allow that copy with
its moments to compete on the next passage. The pair starts
each 96-character suffix with equal weights and adjusts after
each observed character. The better predictor on the full
128 targets gets the only update. The effective rate was
0.0001. Single trained one learner. Permanent had two from
the beginning.

## The alarm and its consequence

Loss after the return on 506 open passages per style, in bits
per character. Lower is better. Change is final Shakespeare
loss minus its value at the end of mixed training for Loss.

| Order | Start | Delay | Loss stories | Loss Shakespeare | Change | Single Shakespeare | Permanent Shakespeare |
|---|---|---:|---:|---:|---:|---:|---:|
| SG | Early | 44 | 1.62991 | 2.43905 | −0.00004 | 2.95087 | 2.44073 |
| GS | Early | 44 | 1.60006 | 2.44646 | +0.00133 | 2.96757 | 2.45281 |
| SG | Late | missed | 1.62301 | 2.94637 | +0.28581 | 2.94637 | 2.44078 |
| GS | Late | missed | 1.59606 | 2.97212 | +0.30825 | 2.97212 | 2.45361 |

Both successes passed all planned 0.03 comparisons including
live performance. Both promoted the snapshot taken after
4,032 stories, before any mixed passage. The practicing
learner received 2,047 and 2,048 Shakespeare updates. The
saved copy got 6,065 and 6,036 mixed stories respectively.
Training switched sides 3,069 and 3,101 times. The first to
last 256 Shakespeare scores improved from 2.872 to 2.444 and
2.924 to 2.463. Final stories cost 0.0100 and 0.0097 against
Single. The two missed cases reproduced Single's forecasts,
as did Progress on all four. Permanent lost at most 0.00467
on Shakespeare through return across the four cases.

## Price and limits

Single predicted 2,097,152 live targets and Permanent twice
that. Each successful Loss run made 64 snapshots, predicted
3,670,016 targets and needed no extra network calls to
monitor. The other Loss runs paid Single's forecast cost.
Progress paid 3,145,728 despite never splitting. Both detectors
reserved two sets of weights and moments, 13,492,224 bytes
of tensor values compared with Single's 6,746,112. These
counts exclude activations and offline scoring. No release
was available after a split.

The timing comparison also changes the learner's history by
32 examples when Shakespeare arrives. It cannot on its own
show that the crossings occurred between checks. Test that
directly by changing just the check frequency. The streams
share passages and benchmarks and give no independent estimate
of the false alarm rate.

## Reproduction

With the prerequisites in the Makefile, run `make run page verify OUT=/tmp/notice-a`.
Repeat into another fresh directory and run
`make compare OUT=/tmp/notice-a REPEAT=/tmp/notice-b`.
Both sets of 18 CPU trajectories matched in online predictions,
probes, decisions, model and optimizer states and HTML. All
27 tests passed before and after. The [independent verifier](../dev/verify_notice.py)
checked histories, costs, assignments, scores and sampled
double precision forecasts. Chromium checked 96 checkpoint
views and 2,048 windows at each of six widths.

[Source checksums](/home/user/data/research/llm-fundamentals/exp_00123/source.sha256) · [260 result files](/home/user/data/research/llm-fundamentals/exp_00123/results.sha256) · [Verification](/home/user/data/research/llm-fundamentals/exp_00123/full.log) · [Repeat](/home/user/data/research/llm-fundamentals/exp_00123/compare.log)
