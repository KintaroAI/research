# F384 · A strong local score can still come from a broken sequence

**Negative** · [Plan](../tasks/00372-subword-switchboard.md)
· [Study](../dev/subword_switchboard.py) · [Policy](../dev/switchboard_policy.py)
· [Tests](../dev/test_subword_switchboard.py) · [CPU audit](../dev/audit384.py)

**The switch recognized 66.94% of touching versus interrupted
questions. It improved interrupted orders to 10.00%, but lost
more touching orders than it gained.** Averaged equally, it got
28.74% right, behind using the local forecasts throughout at 29.79%.

## Reuse two skills without telling them which to use

Each of four fragments gives two vectors from one frozen
[F354](../00354-subword-relative/README.md) writer. **Split**
estimates which fragments fit next to each other from predictions
of neighboring embeddings. **Link** learned relative positions
and pair scores directly across interruptions in
[F379](../00379-subword-arrange/README.md).

Calibrate on 512 F348 pilot stories, each shown once with all
four pieces touching, once with 16 subwords removed between
each pair. Choose Split when its best of 24 path totals reaches
1.19520, the threshold that best identified touching pieces on
the pilot. The full precision threshold is stored. This got 72.66%
of the pilot labels right. **Blend** instead uses a fixed mixture
of scores after scaling by their within-question spread on the pilot.
The best weight for exact order there was 70% on Split. **Half**
uses 50%. Both readers saw the very same messages.

Test on the 3,840 [F376](../00376-subword-width/README.md) stories
used previously for retrieval. This is their first ordering test.
The passage sample also differs in length from F379. F376 chose
interior windows of 288 subwords, F379 of 224. Here we use the
first 224 within F376's larger windows. That can shift the local
story cues. Both primary placements had over 99.97% exact
16-subword messages.

| Rule | Touching | Gap 16 | Equal average |
|---|---:|---:|---:|
| Split | 54.22% | 5.36% | 29.79% |
| Link | 11.41% | 13.23% | 12.32% |
| Switch | 47.47% | 10.00% | 28.74% |
| Reversed decision | 18.15% | 8.59% | 13.37% |
| Shuffled decision | 39.30% | 8.65% | 23.97% |
| Rotate within placement | 46.28% | 9.51% | 27.89% |
| Blend | 52.27% | 8.18% | 30.22% |
| Half | 45.70% | 10.26% | 27.98% |
| Told the placement | 54.22% | 13.23% | 33.72% |

A perfectly informed choice given the answers would reach 37.85%
by accepting any exact order either reader recovered. Only the
two bottom references, known placement and perfect choice, have
special information.

The switch chose Split on 81.20% of touching and 47.32% of gapped
questions. The latter often had strong-looking local connections.
Against using Split on touching questions, Switch lost 6.74 points
[5.91, 7.63]. Against Link on gaps it lost 3.23 [2.40, 4.06].
Both missed their retention margins. Averaged over both tasks,
Switch beat a shuffled decision by 4.77 points [3.95, 5.60] but
lost to Split by 1.05 [0.40, 1.71] and to Blend by 1.48
[0.66, 2.32]. Intervals use 5,000 paired story resamples.

Switch got 9.35% on gaps of eight, 9.51% on gaps of 32 and
12.70% on sentence openings. Link alone did better on all three
at 12.63%, 12.99% and 14.98%. Even when told the true distance,
Link missed the 15% gap-16 goal. Test how much ordering a **new**
reader can learn from these messages when trained on both distances
[directly](../00388-subword-transferread/README.md).

## Reproduce

Use source `455271bf` with the F379 and F376 archives and their
dependencies. From this directory on a 3090 set fresh OUT and run
`make test preflight`. Check admission before `make run verify`.
Five tests, both family forecasts on F379, fresh-process replay,
a separate CPU recount of calibration, scores, thresholds and
intervals, and both full suites passed. The original weights stayed
frozen. Artifacts are in
`~/data/research/llm-fundamentals/exp_00384/`.
