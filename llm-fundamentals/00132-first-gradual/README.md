# F00132 · Can two hard passages protect a first encounter with Shakespeare?

**Complete · 28 December 2026** · Source `exp/00132` (`82f3aed0`) · [Plan](../tasks/00120-first-gradual.md) · [Training](../dev/first_gradual.py) · [Reproduce](Makefile)

**Twice split after the second Shakespeare passage in both
runs.** Its backup was only four updates old and had already
practiced the first passage. That copy went on to take 1,998
and 2,021 of the 2,048 Shakespeare updates. After the return
to stories, Twice beat Single by 0.493 and 0.514 bits per
character on Shakespeare. Rolling missed the change both
times. Both detectors stayed quiet in the paired controls.

[Inspect the alarm, updates and tests](/home/user/data/research/llm-fundamentals/exp_00132/001_first_gradual/comparison.html) · [Scores](/home/user/data/research/llm-fundamentals/exp_00132/001_first_gradual/summary.json)

## A first encounter at low density

Start with the two [F128](../00128-first-shakespeare/README.md)
models trained from scratch on 32,768 GPT-3.5 TinyStories.
Keep their weights, AdamW moments and clocks. Use the
[F127 schedule](/home/user/data/research/llm-fundamentals/exp_00127/001_gradual/comparison.html)
of 4,068 stories, 8,192 mixed passages and 4,124 more stories.
Across eight blocks of 1,024, Shakespeare's share rises from
32 to 480 passages in increments of 64. For each seed also
train one reader with each Shakespeare passage replaced by
its paired story. Check both detectors on this trace without
acting. Reordering changed 8,187 control positions versus F128.

Use **Twice** from [F131](../00131-twice/README.md) unchanged.
Starting at passage 257, call a passage hard when both the
first 32 and last 96 targets have mean loss over three sample
standard deviations above their own preceding 256-passage
mean. Two hard passages within 128 activate the latest
snapshot on the next passage. Snapshots refresh every 64
passages. Rolling checks whether mean suffix loss over the
last 32 exceeds the preceding 256 mean plus 15/16 of its
sample standard deviation. Single learns alone. Permanent
starts with two identical copies. No labels, replay, arrival
hints or test feedback. The closed exam stayed sealed.

For a pair, start each 96-character suffix with equal weights
and adjust after each observed character. Give the only update
to the better predictor over all 128 targets, first on ties.
Keep the effective rate of 0.0001 and norm clip of one.

## What the detectors saw

Shakespeare first appeared at positions 22 and 32 in the mix.
Across both passages and seeds, the smallest excess above
the reference mean was 3.19 standard deviations for prefixes
and 5.27 for suffixes. The second event triggered
promotion at passage 4,100 using the state at 4,096. Rolling's
recent mean stayed below threshold throughout. On ordinary
stories alone, seed 2702 had two hard passages and 2703 had
three. None occurred close enough together to trigger Twice.

## What survived

Frozen loss on 506 open passages per style, lower is better.
The first three scores measure Shakespeare before mixing,
after mixing and after the return. Return cost is the last
change, computed before rounding. Rolling exactly matched
Single's forecasts and decisions throughout.

| Seed | Rule | Before | Mix end | Final | Return cost | Final stories |
|---|---|---:|---:|---:|---:|---:|
| 2702 | Single | 3.23133 | 2.60519 | 3.02311 | +0.41792 | 1.65912 |
| 2702 | Permanent | 3.22095 | 2.52326 | 2.53806 | +0.01479 | 1.69416 |
| 2702 | Twice | 3.23133 | 2.51204 | 2.53050 | +0.01845 | 1.67409 |
| 2703 | Single | 3.22631 | 2.60908 | 3.01447 | +0.40539 | 1.63647 |
| 2703 | Permanent | 3.19115 | 2.50418 | 2.52776 | +0.02358 | 1.67030 |
| 2703 | Twice | 3.22631 | 2.50438 | 2.50066 | −0.00372 | 1.65184 |

Twice passed every required comparison. Its extra loss on
final stories versus Single was 0.0150 and 0.0154, within
0.03. Both final scores and all four live losses beat Permanent
in each seed. Live Shakespeare loss improved from 3.011 to
2.545 and 2.980 to 2.533 over the first and last 256 examples.

The backup took 208 and 234 of the first 256 Shakespeare
updates. It then took 1,790 and 1,787 of the remaining 1,792.
It also took 1,123 and 938 mixed stories, then only eight and
11 updates on return. The update recipient switched 3,620
and 3,598 times. The backup alone finished at 2.52027
and 2.49026 on Shakespeare.

## Cost and limits

The inherited training cost 4,194,304 target forecasts per
seed. Each arm made another 16,384 updates. Monitoring reused
forecasts. Twice checked 3,844 passages and made 65 snapshots.
Rolling checked 16,097 and made 256. Twice used 3,669,504
live forecasts, 524,800 fewer than Permanent (12.5%).
Single and Rolling used 2,097,152. Offline probes cost
1,295,360 forecasts for Twice, 1,554,432 for Permanent and
777,216 each for Single and Rolling. Both detectors and
Permanent reserved 13,492,224 bytes for weights and moments,
twice Single's count. This excludes activations and logs.

[F130](../00130-rare-passages/README.md) selected Twice
using this schedule with different histories. These two
starts share texts and timing. They show that prior Shakespeare
practice was unnecessary here. Test fresh schedules and
clusters of difficult ordinary stories before inferring a
false alarm rate.

## Reproduction

With the F127 and F128 archives, run `make run page verify OUT=/tmp/first-a`.
Repeat into a new directory with `GRADUAL` and `NEW` set to
their reproductions. Use `make compare OUT=/tmp/first-a REPEAT=/tmp/first-b`.
The archived key `Fresh` selects F125's checkpoint times.
Both practice and control rows match F127 Gradual exactly.

All ten CPU trajectories matched in forecasts, decisions,
weights, moments, scores and HTML. All 39 tests passed before
and after. The [self-review](../dev/verify_first_gradual.py)
used separate code to rebuild both streams, check 48-byte
separation, starts, shared histories, alarms, choices, costs,
criteria and sampled double precision predictions.
[Chromium](/home/user/data/research/llm-fundamentals/exp_00132/browser.log)
checked 48 views and 1,024 windows at each of six widths.

[Alarm details](/home/user/data/research/llm-fundamentals/exp_00132/metrics.log) · [Source checksums](/home/user/data/research/llm-fundamentals/exp_00132/source.sha256) · [148 result files](/home/user/data/research/llm-fundamentals/exp_00132/results.sha256) · [Verification](/home/user/data/research/llm-fundamentals/exp_00132/full.log) · [Repeat](/home/user/data/research/llm-fundamentals/exp_00132/compare.log)
