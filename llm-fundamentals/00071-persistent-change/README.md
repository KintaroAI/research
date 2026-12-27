# F00071 · Does a lasting change warrant an alarm?

**Complete · Qualified for a training trial · 2026-12-27** · [Plan](../tasks/00058-persistent-change.md) · [Detector](../dev/persistent_change.py) · [Independent check](../dev/check_persistent_change.py) · [Makefile](Makefile)

**Requiring 32 uninterrupted crossings caught 14 of 14 changes and
kept all 14 same-source controls quiet.** Both scores passed. Use the
simpler **All** score in a neural trial. It confirmed changes after
53–92 new excerpts, including the wait. Only the next excerpt could
benefit from the alarm.

There is a fragile case. In one TinyStories passage, a single score
just **0.11% below the threshold** separated false runs of 24 and 20
excerpts. The same passage appears in two tests. The detector still
needs testing on other ordered texts.

[Explore the two clocks](/home/user/data/research/llm-fundamentals/exp_00071/comparison.html) · [Results](/home/user/data/research/llm-fundamentals/exp_00071/summary.json) · [Scores and streaks](/home/user/data/research/llm-fundamentals/exp_00071/scores.npz) · [Audit](/home/user/data/research/llm-fundamentals/exp_00071/audit.json) · [Hashes](/home/user/data/research/llm-fundamentals/exp_00071/SHA256SUMS)

## What persistence bought

[F00069](../00069-broad-change/README.md) fired on the first unusual
score. Its brief false spikes inspired the 32-excerpt test. The four
original ordered cases count as development data. The other six orders
provided 24 additional cases under the fixed rule.

| Score | Decision | Original four | Additional 24 | Total |
| --- | --- | ---: | ---: | ---: |
| All | First crossing | 2 | 22 | 24/28 |
| All | 32 in a row | 4 | 24 | 28/28 |
| Broad | First crossing | 0 | 20 | 20/28 |
| Broad | 32 in a row | 4 | 24 | 28/28 |

Every single-crossing failure was an early alarm in document order.
For shuffled inputs both single-crossing scores already passed all 20
cases. There the wait bought no extra correct decisions. It cost All
another 31 excerpts at each switch. In reverse order at seed 2911, Broad
crossed briefly on new row 24, reset and started its winning run on row 26.
It confirmed at 57.

## Timing

S denotes Shakespeare and G denotes GPT-4 TinyStories. Each switch
followed 6,144 familiar excerpts. Delays below count all new excerpts
through the first confirmation. The entire 32-row run had to start
after the change and end within 128 rows. The last two columns give
the longest uninterrupted run during the familiar portions or either
same-source control. All controls stayed silent under both rules.

| Order | All S → G | All G → S | Broad S → G | Broad G → S | Longest false All | Longest false Broad |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original documents | 83 | 75 | 77 | 75 | 15 | 10 |
| Shifted documents | 92 | 81 | 88 | 85 | 24 | 19 |
| Shuffle 2701 | 53 | 57 | 53 | 59 | 0 | 0 |
| Shuffle 2811 | 58 | 61 | 61 | 63 | 0 | 0 |
| Shuffle 2841 | 61 | 57 | 59 | 61 | 0 | 0 |
| Shuffle 2901 | 61 | 59 | 65 | 59 | 0 | 0 |
| Shuffle 2911 | 60 | 54 | 59 | 57 | 0 | 0 |

In the viewer, open **Shifted order**, **TinyStories → Shakespeare**,
**All**. Select **Longest false run**, then **Next**. At 2,653 the
score fell to 1,149.34 against 1,150.65. This one row reset the counter.
All other 44 rows from 2,629 through 2,673 exceeded the threshold.
Choose **Winning run starts** to see the actual change cross on new row
50. **Confirmation** occurs on new row 81, after 32 consecutive scores.
In this example row 82 is the first new prediction the detector can alter.

## Mechanism

For each of 27 preceding symbols, compare its empirical successor
distribution over the latest 64 excerpts with that over the disjoint
older history. Weight equal-mixture Jensen–Shannon divergence in base
two by `4 n m / (n + m)` for recent and older counts n and m. Missing
contexts score zero. All adds all contributions. Broad first removes
the four largest. Choose each threshold once as 1.5 times that rule's
maximum in rows 513–1,024. A score strictly above the threshold advances
the count. A tie or lower value resets it. The first count of 32 latches
the alarm. The earliest possible confirmation is at 1,056.

To use the [CPU detector](../dev/persistent_change.py), pass one full
129-byte NumPy array of type `uint8` at a time, with lowercase ASCII
letters and spaces. Each row supplies 128 adjacent transitions. Process
the current excerpt before updating the detector. Switch only on a
later excerpt, without replaying the waiting period.

```python
from persistent_change import Alarm

detector = Alarm("All")
for row in excerpts:
    process_one_excerpt(row)
    detector.observe(row)
    if detector.first == detector.t:
        prepare_for_next_excerpt()
```

The detector receives no source labels or change time. It retains counts
and a ring of 64 transition histograms, with no raw text. The two scores
together require 55,436 bytes of persistent arrays, including 16 bytes
for the new counters. This excludes Python objects, temporary workspace
and external diagnostics. No neural training took place here.

## Coverage and limits

- The shifted order starts at training row 1,025 and runs through 7,168
  before switching. The following 128 rows come from 7,169–7,296 of the
  other source. The controls continue on the same source. These endings
  are beyond the original training slice. The shifted prefix still
  overlaps the original documents.
- Each shuffle permutes 6,144 training rows once, using the listed seed
  for S and the next for G. The switch uses the first 128 rows of the
  other permutation. In these and the original document controls, rows
  3,009–3,136 move to the end of the initial source, creating two jumps.
  These streams reuse text and each source has just one original order.
- Adjacent scores share 63 of 64 recent excerpts. A full run therefore
  contains correlated evidence. Although all confirming **scores** came
  after the switch, their recent windows can include older observations.
  Warmup assumes a stable source. The detector latches once. It has no
  test here for return visits, repeated switches, related domains or
  whether training a new predictor will pay off.

## Reproduction

All 15 tests passed. A full repeat reproduced all 174,080 observations
and decisions. Original context scores and totals matched F00069 byte
for byte on 24,832 rows. Independent text reconstruction, prefix counts,
the entropy identity and a separate 32-row count verified every crossing,
run and confirmation. Maximum absolute score disagreement was below
3 × 10⁻¹¹. The offline viewer matched every recorded run length and
passed 1,345 interactive checks plus desktop and mobile layout checks.

With the same [training files](../dev/matched_text.py), Python environment
and F00063 and F00069 archives, run `make test verify` from this folder
to verify the saved run. To regenerate in an empty directory, run

```sh
make run OUT=/tmp/F71-copy
make verify OUT=/tmp/F71-copy
make page OUT=/tmp/F71-copy
```
