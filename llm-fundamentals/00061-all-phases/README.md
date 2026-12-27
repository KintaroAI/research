# F00061 · Can every excerpt start a useful comparison?

**Complete · Confirmation failed · 2026-12-27** · [Plan](../tasks/00048-all-phases.md) · [Online detector](../dev/all_phases.py) · [Independent audit](../dev/check_all_phases.py) · [Makefile](Makefile)

**Starting a copy every excerpt fixed all 12 timing misses from
[F00060](../00060-transition-alarm/README.md).** All 32 shifted cases
were detected within 26 excerpts. **One of four new confirmation cases
still failed.** With shuffle 2791, the change from TinyStories to
Shakespeare produced only 55.61 bits of savings at its peak. It needed
more than 64.

There were no premature alarms. The rule required success on every
schedule. We would hold off on using it for automatic recruitment.
The planned document-order and story-to-story checks were skipped after
the confirmation miss.

[Inspect all copies at the missed change](/home/user/data/research/llm-fundamentals/exp_00061/comparison.html)
· [Every case](/home/user/data/research/llm-fundamentals/exp_00061/summary.json)
· [Raw scores](/home/user/data/research/llm-fundamentals/exp_00061/scores.npz)
· [Audit](/home/user/data/research/llm-fundamentals/exp_00061/audit.json)
· [Checksums](/home/user/data/research/llm-fundamentals/exp_00061/SHA256SUMS)

## Which changes triggered the alarm?

S is normalized Shakespeare. G is the GPT-4 subset of TinyStories.
Each shuffle uses the listed seed for S and the next integer for G.
SG starts on Shakespeare, GS on stories. After 6,144 familiar excerpts
the detector has 32 new ones to signal. Delay counts new excerpts,
starting at one. Peaks show the best current savings in bits, measured
separately before and after the change across all 16 start phases.

| Shuffle | Direction | Two-copy delay | All-phase delay | Familiar peak | New peak |
|---|---|---:|---:|---:|---:|
| 2701 original | SG | 18 | 16 | 47.94 | 122.99 |
| 2701 original | GS | 16 | 16 | 41.96 | 100.57 |
| 2781 confirmation | SG | 21 | 17 | 21.10 | 107.28 |
| 2781 confirmation | GS | Miss | 17 | 47.15 | 65.98 |
| 2791 confirmation | SG | 7 | 7 | 36.17 | 120.10 |
| 2791 confirmation | GS | Miss | Miss | 33.07 | 55.61 |

The original two-copy scores reproduce F00060. For confirmation the
two-copy column uses the same two start phases, 0 and 8, within the new
run. The confirmations are new permutations of familiar text.

The missed case had a copy starting exactly on the first new excerpt.
That copy led at the peak on new row 10. A second rise reached 54.85
bits on row 30. Changing the start phase alone cannot supply the missing
evidence on this stream. Another confirmation narrowly passed, with a
peak of 65.98. The threshold stayed fixed throughout.

## Moving the boundary

Use the 2751 shuffle and cut zero through 15 excerpts from the end of
the familiar source. All 16 cuts per direction share the same 32 new
excerpts. They test sensitivity to timing and share most of their data.

| Direction | Two copies | All 16 copies | New delay at every cut | Winning copy starts on new row | Age at signal |
|---|---:|---:|---:|---:|---:|
| SG | 16/16 | 16/16 | 26 | 21 | 6 |
| GS | 4/16 | 16/16 | 17 | 2 | 16 |

The two-copy GS detector succeeded only at cuts 1, 3, 9 and 11. The
all-phase detector picked the same relative start at every cut, even
though the winning phase cycled through all 16 slots. The threshold was
crossed at 68.31–68.50 bits for GS and 73.59–73.64 bits for SG. For GS
the winning copy used its entire lifetime. For SG six excerpts sufficed
once the informative stretch arrived.

## Online rule

The only change was to start a new copy on every row after 128 rows
of warmup. The previous rule started a copy every eighth row. All these
settings stayed fixed.

- Each excerpt supplies 128 adjacent-character transitions within one
  129-character row. The stable 27 × 27 table starts with 0.5 count per
  pair and accumulates every observed transition.
- A copy begins with 512 virtual observations proportional to the stable
  joint counts. It starts with the same conditional probabilities.
- Each table forecasts the full excerpt before updating. The copy adds
  the bits it saved over the stable table to its own total. A negative
  gain counts against it. Include its 16th score, then replace it before
  its next forecast.
- Trigger only on the first total strictly above 64 bits. The reported
  score at each update is the maximum **currently active** total. The
  detector continues after a crossing without resetting at a change.
  It never receives a source, boundary or expected duration.

The [reusable class](../dev/all_phases.py) accepts one NumPy uint8 array
of length 129 with lowercase ASCII letters and spaces. The return value
is zero during warmup. The first alarm, when present, counts all calls
to observe, including warmup.

```python
from all_phases import Alarm

detector = Alarm()
for row in excerpts:
    score_bits = detector.observe(row)
    first_alarm = detector.first  # None until the first crossing
```

## Resources and limits

The 17 double-precision transition tables occupy 99,144 bytes. Current
and cumulative gains add 256 bytes for **99,400 bytes of persistent
detector arrays**. This excludes Python object overhead, scalar fields,
the shared alphabet lookup, temporary arrays and evaluation logs.
At full activity each excerpt needs 17 table forecasts versus three
with the original detector. The neural network had no role in this test.

The 38 cases reuse eight distinct familiar permutations. Counting the
37 successes as independent trials would overstate the evidence. The
64-bit threshold has no formal false alarm guarantee. A detector that
marks a change also leaves open whether another prediction model is worth
allocating, whether it learns well and whether the original skill survives.

## Verification and reproduction

Run from this directory with the topic environment and archived F00060
data. Set `BASE` to point to another copy of that archive.

```sh
make test
make run OUT=/tmp/F61-copy
make verify OUT=/tmp/F61-copy
make page OUT=/tmp/F61-copy
```

All 17 [tests](../dev/test_all_phases.py) passed. The two embedded original
phases reproduced every recorded F00060 score byte for byte on all 34
shared schedules. The runner stores one familiar prefix per shuffle and
direction and forks the complete detector state at each cut. Verification
rebuilt it from scratch and matched every stored value.

The independent implementation reconstructed each complete stream,
including every shared prefix. It calculated scores from raw transition
counts strictly before each row, grouped by copy age. All prefix decisions
agreed across 234,448 row comparisons including repetitions. Maximum
absolute error was below 1.03 × 10⁻¹² bits, inside the 10⁻⁷ tolerance.
The [offline viewer](../dev/all_phases.html.in) contains the cumulative
scores at every step and marks the change only for inspection.
