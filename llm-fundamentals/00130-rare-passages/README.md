# F00130 · Does repeated surprise reveal a gradual change?

**Complete · 28 December 2026** · Source `exp/00130` (`d773233d`) · [Plan](../tasks/00118-rare-passages.md) · [Detector](../dev/rare_passages.py) · [Reproduce](Makefile)

**Two rare passages were enough here.** Twice found both
gradual arrivals at passage 32 and all six abrupt changes
within 19. It stayed quiet on six ordinary story streams.
A single difficult passage triggered too soon in every case.
This test used archived predictions. No learner split or
changed an update.

[Inspect every event](/home/user/data/research/llm-fundamentals/exp_00130/001_rare/comparison.html) · [Scores](/home/user/data/research/llm-fundamentals/exp_00130/001_rare/summary.json) · [Positions](/home/user/data/research/llm-fundamentals/exp_00130/001_rare/events.json)

## Compare five causal checks

Read pre-update losses from one continually trained reader.
Use [F123](../00123-notice-style/README.md) Early, Late
and Plain, [F125](../00125-rolling-loss/README.md) Fresh
and control, and [F127](../00127-gradual-style/README.md)
Gradual and control. Each of the two prior practice orders,
Shakespeare then stories (SG) or the reverse (GS), had seven
streams of 16,384 passages. The first alarm could affect only
the next prediction. No identity labels entered the detector.

- **Mean** compares 32 recent suffix losses with the prior
  256. Use the same 15/16 standard deviation margin as F125.
- **Suffix** asks whether this passage's final 96 targets cost
  more on average than the previous 256 suffixes' mean plus
  three sample standard deviations.
- **Both** also requires the first 32 targets to exceed their
  own threshold on that same passage.
- **Twice** asks for two Both hits in the last 128 including
  this one. **Four** asks for four Suffix hits in that span.

Mean checks 16,097 times per stream from 288. Individual
passage checks start at 257 for 16,128 opportunities. Twice
can keep 256 pairs of scalar costs and the last hit time.
All rules use existing forecasts. Later detections are for
diagnosis only. No additional model calls, learning, probes
or access to the closed exam.

## The first opportunity

Delays from the start of mixing, including ordinary examples
before the first Shakespeare passage. The last column shows
the two passages satisfying Twice. All 16 contributions were
Shakespeare. Some occur in more than one test.

| Order and mix | Shakespeare in 128 | Mean | Four | Twice pair |
|---|---:|---:|---:|---:|
| SG Early | 39 | 23 | 18 | 6, 19 |
| SG Late | 39 | 20 | 18 | 6, 19 |
| SG Fresh | 31 | 18 | 15 | 4, 15 |
| SG Gradual | 3 | missed | 249 | 22, 32 |
| GS Early | 39 | 20 | 19 | 6, 19 |
| GS Late | 39 | 20 | 19 | 6, 19 |
| GS Fresh | 31 | 17 | 16 | 4, 5 |
| GS Gradual | 3 | missed | 251 | 22, 32 |

In Gradual the first three Shakespeare passages arrived at
22, 32 and 106. The first two stood out even while most
passages still looked ordinary. A rolling mean diluted that
evidence. Mean reproduced the original six hits and two misses.

## The cost of one event too few

On plain stories Suffix first fired at passage 312 in SG
and 287 in GS. Both first fired at 366 in every history.
The same false alarms preceded every mixture. Each ordinary
stream contained 85–92 difficult suffixes and four to seven
Both events. No two Both events fell within 128 passages,
but four difficult suffixes occurred together in four of
the six plain streams. Four first alerted at 6,887 on SG
Plain, 11,530 on GS Plain and 14,562 on both reordered GS
controls.

Only Twice met every timing and safety condition. These
streams share a seed, ordinary passages, much of their
history and one gradual schedule. Overlapping windows
provide little evidence about false alarms on fresh stories.
Use Twice unchanged in actual learning and test its timing
on independently sampled ordinary material. A timely split
might still fail if the two copies behave alike.

## Reproduce

[Plan](../tasks/00118-rare-passages.md) `97efc02e` preceded
analysis. With all three earlier archives run
`make run verify OUT=/tmp/rare-a`. Repeat on reproduced
inputs and use `make compare OUT=/tmp/rare-a REPEAT=/tmp/rare-b`.
[Separate reconstruction](../dev/verify_rare_passages.py)
[checked all 229,376 passages](/home/user/data/research/llm-fundamentals/exp_00130/run.log)
and the [repeat matched byte for byte](/home/user/data/research/llm-fundamentals/exp_00130/compare.log).
[Five tests](/home/user/data/research/llm-fundamentals/exp_00130/tests-after.log)
passed before and after. [Offline browser checks](/home/user/data/research/llm-fundamentals/exp_00130/browser.log)
covered 70 selections and 1,792 windows at each of six widths.

[Source hashes](/home/user/data/research/llm-fundamentals/exp_00130/source.sha256) · [Result hashes](/home/user/data/research/llm-fundamentals/exp_00130/results.sha256)
