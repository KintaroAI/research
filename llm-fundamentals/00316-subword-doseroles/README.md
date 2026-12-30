# F316 · Can more practice with unusual words improve roles?

**Complete · Four improved both outcomes**
· [Plan](../tasks/00304-subword-doseroles.md)
· [Study](../dev/subword_doseroles.py)
· [Tests](../dev/test_subword_doseroles.py)
· [Audit](../dev/audit316.py)
· Code `beb48902` · `exp/00316`
· [Results](/home/user/data/research/llm-fundamentals/exp_00316/001_doseroles/verified.json)

**Replacing four random subwords in each 64 during training
improved both literal copying and a separate supervised test of
who gave what to whom.** Eight was stronger on literal copying
but its role improvement remained uncertain.

## Hold the readout method fixed

Use [F314](../00314-subword-dose/README.md)'s frozen writers and
the exact [F302](../00302-subword-roletransfer/README.md)
one-substitution control. For the copy score, open the saved
1,024-byte root and parse the known event location. Require a
valid verb and preposition, the two people in the right roles and
the correct object. Count all 3,072 passages, including invalid ones.

| Replacements | Event tokens | Object slot | Both roles | All arguments | Whole event |
|---|---:|---:|---:|---:|---:|
| 1 | 88.13% | 74.38% | 43.88% | 1,073 (34.93%) | 9.77% |
| 4 | 96.33% | 89.19% | 67.68% | 1,871 (60.90%) | 53.55% |
| 8 | 97.19% | 86.95% | 78.12% | 2,085 (67.87%) | 62.73% |

Four repaired 1,031 argument triples and damaged 233 compared
with one, a gain of 25.98 points [5.76, 43.03]. Eight fixed
1,265 and damaged 253, a gain of 32.94 points [9.24, 55.11].
Specific names still got worse. Passages involving Fred went
from 361/384 correct with one replacement to 144 and 147.

## Ask which way the handoff went

Fit each writer's readouts independently on the same other
examples. Exclude the tested names and nouns in fitting. For
Expanded, regenerate four 16-ID children from each root and add
their compatibility scores with the query. The readout trained
on isolated events. Neither the location nor the decoded text
enters ranking. Choose between the correct and reversed transfer,
12,288 choices with ties split. Chance is 50%.

| Replacements | Expanded | Forward | Backward | Same order | Opposite | Held locations | Best damaged fit | Right and readable |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 67.90% | 82.91% | 52.88% | 68.12% | 67.68% | 68.31% | 50.36% | 34.00% |
| 4 | 78.07% | 93.02% | 63.12% | 79.07% | 77.07% | 77.98% | 50.16% | 60.59% |
| 8 | 73.01% | 90.07% | 55.96% | 72.79% | 73.24% | 72.92% | 50.24% | 58.16% |

Four gained 10.17 points [1.96, 18.58] on Expanded and 26.59
[13.58, 39.66] jointly. Its location scores were 78.39%,
78.35%, 77.93% and 77.60%, with 63.87–97.98% across held actor
pairs. Eight gained 5.12 points [−2.69, 12.35] and 24.16
[10.47, 39.44] jointly. Its location scores were 72.95%, 72.79%,
73.27% and 73.05%, with 58.92–88.09% across actor pairs.
Five thousand paired resamples of noun rows crossed with actor
pairs keep grammar and position, with fixed readouts. The
interval on Eight includes no change. These comparisons against
one do not establish a difference between Four and Eight.

## Additional information changes the question

| Access | One | Four | Eight |
|---|---:|---:|---:|
| Direct, trained on full passages | 71.38% | 74.80% | 73.79% |
| Readout trained on isolated events applied to root | 50.82% | 50.20% | 50.45% |
| Decode and re-encode words | 71.97% | 78.75% | 80.42% |
| Give location | 73.96% | 80.29% | 80.10% |
| Keep four real children | 77.49% | 81.54% | 81.95% |
| Isolated event | 97.86% | 96.74% | 95.35% |
| Expanded with original F263 readout | 57.23% | 50.85% | 51.72% |
| Give both queries and require different choices | 85.84% | 99.77% | 99.64% |

Four passed the relative improvement test. All writers missed
[F300](../00300-subword-unfold/README.md)'s stricter absolute
screen. Almost perfect two-query assignment depends on a promise
the ordinary problem lacks. Unchanged readouts can lose much of
the benefit. This is a narrow, scripted test with a shared
training start and familiar constructions.

Four tests, exact Uniform replay, fresh predictions, independent
CPU recount and both shared suites passed. The archive includes
actor, noun, position, grammar and marker details.

## Reproduce

Use the [archived inputs](Makefile) and a new output directory.
The closed exam stayed sealed.

```sh
export OUT=$(mktemp -d) CUDA_VISIBLE_DEVICES=1
make test preflight
```

Check [requirements](../tasks/00304-subword-doseroles.json), then run

```sh
make run verify
cmp "$OUT/scores.json" "$OUT/verified.json"
```
