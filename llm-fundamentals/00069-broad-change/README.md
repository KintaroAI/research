# F00069 · Did many character contexts change together?

**Complete · Ordered tests failed · 2026-12-27** · [Plan](../tasks/00056-broad-change.md) · [Code](../dev/broad_change.py) · [Audit code](../dev/check_broad_change.py) · [Makefile](Makefile)

**Dropping the four largest changes made the detector worse.** Broad
raised an early alarm in all four ordered streams. Keeping all contexts
passed the two cases starting on Shakespeare and failed both starting
on TinyStories.

The durations were more promising. False spikes lasted at most **15
excerpts**. After the actual switches the scores stayed above threshold
for **77–85 consecutive excerpts**, through the end of every stream.
This observation suggests a separate test of persistence. The current
test counts the first crossing only.

[Inspect every row and run](/home/user/data/research/llm-fundamentals/exp_00069/comparison.html) · [Results](/home/user/data/research/llm-fundamentals/exp_00069/summary.json) · [Scores](/home/user/data/research/llm-fundamentals/exp_00069/scores.npz) · [Checks](/home/user/data/research/llm-fundamentals/exp_00069/audit.json) · [Hashes](/home/user/data/research/llm-fundamentals/exp_00069/SHA256SUMS)

## The first alarm

S denotes Shakespeare and G denotes GPT-4 TinyStories. The two switches
came after 6,144 rows in document order. Detection had to occur within
128 new rows. For the same-source controls we moved rows 3,009–3,136
to the end of their own text, preserving their order. These controls
required silence across both jumps and all other eligible rows. The
earlier peak covers eligible rows before the last 128. Margins are
peak score minus the rule's frozen threshold.

| Stream | Rule | Threshold | Earlier margin | Last 128 margin | First alarm | Outcome |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| S → G | All | 1,445.90 | −34.42 | +847.66 | 6,196 | Pass at new row 52 |
| S → G | Broad | 880.11 | +20.66 | +644.02 | 1,270 | Premature |
| G → S | All | 1,238.52 | +146.65 | +1,018.98 | 3,657 | Premature |
| G → S | Broad | 833.04 | +41.55 | +638.51 | 3,659 | Premature |
| S only | All | 1,445.90 | −34.42 | −594.82 | — | Quiet |
| S only | Broad | 880.11 | +20.66 | −342.26 | 1,270 | False alarm |
| G only | All | 1,238.52 | +142.02 | −559.93 | 3,529 | False alarm |
| G only | Broad | 833.04 | +39.74 | −357.05 | 3,531 | False alarm |

Broad failed the first stage. We stopped before scheduled shuffles
2701, 2811 and 2841. The controls reuse the same troublesome passages.
The Shakespeare alarm predates either reordering. The TinyStories alarms
shifted exactly 128 rows earlier after we moved the preceding block.
Neither final same-source jump produced a crossing under either rule.

## What made the score jump?

[F00066](../00066-delayed-check/README.md) found a false alarm dominated
by one character pair in *servingman*. Try **Calibration peak** in the
viewer. The 64-row Shakespeare window ending at 842 contains 45 instances
of that word. The four largest contexts accounted for 39.13% of its
score, so trimming also lowered the calibrated threshold.

Choose **First Broad alarm**. At 1,270 we dropped the contributions
of `n`, space, `u` and `i`. The remaining score still reached 886.99
against 880.11. At the local peak three rows later, the window had 43
instances of *lady*, 40 of *gloucester* and 39 of *anne*. The largest
four contexts explained just 33.94% there. The total score of 1,363.52
was below All's threshold. Removing a larger fraction during calibration
than during this passage led to the false alarm.

On TinyStories both rules saw the largest contributions from space,
`u`, `r` and `i` at their first alarms. The Broad peak at 3,660 sat
in a passage with 36 instances of *journal* and 27 of *friends*.
Word counts describe the windows after scoring. They do not identify
a cause. A single local topic can affect many neighboring letter pairs.

## How long did the evidence last?

Each number below counts an uninterrupted run of scores above the
original threshold. The final column reports the onset in new excerpts
after the transition. It is diagnostic when a rule already fired early.

| Stream | Rule | Earlier run lengths | Final 128 run lengths | First crossing on new text |
| --- | --- | --- | ---: | ---: |
| S → G | All | None | 77 | 52 |
| S → G | Broad | 5, 1, 1 | 83 | 46 |
| G → S | All | 15, 12 | 85 | 44 |
| G → S | Broad | 10, 2 | 85 | 44 |
| S only | All | None | None | — |
| S only | Broad | 5, 1, 1 | None | — |
| G only | All | 15, 10 | None | — |
| G only | Broad | 10 | None | — |

Neighboring windows share 63 of 64 excerpts. Long runs therefore
provide correlated evidence. Both true runs were still active when
recording ended. A persistence requirement needs its own prospective
test on additional orders and must count the entire delay.

## Causal score and cost

Observe 128 transitions between adjacent characters per excerpt. Keep a
histogram for the latest 64 excerpts, including the current one, and a
disjoint cumulative reference covering everything earlier. For each
preceding character, compute the equal-mixture Jensen–Shannon divergence
J of the two empirical successor distributions in base two. Weight it by
`4 n m / (n + m)` for counts n and m in the two histograms. A missing
context scores zero. All sums 27 contributions. Broad discards the largest
four each row and sums the remaining 23. These are distribution distances,
without a direct interpretation as forecast savings.

**The first 1,024 rows cannot trigger an alarm.** Rows 1–512 accumulate
counts. Each rule sets its threshold to 1.5 times its own maximum over
513–1,024. Starting at 1,025, the first score strictly above that value
triggers an alarm after the current excerpt. This warmup assumes stable
initial data and leaves early changes untested.

The combined detector's arrays occupy 55,420 bytes, including a 46,656-byte
ring of 64 transition histograms. This excludes Python objects, temporary
workspace and observer logs. It stores no raw text, uses no labels or
change clock, and trains no Transformer. We used only training excerpts.

## Verification

All 10 tests passed. Corpus and order hashes matched
[F00063](../00063-longer-comparison/README.md). The repeat matched all
scores and decisions exactly. An independent computation used prefix
counts and the entropy identity for J over 24,832 rows, 22,784 scored,
20,736 eligible. Every crossing matched and the maximum difference was
below 2.52 × 10⁻¹¹. The offline viewer passed checks across all rows
and 238 interactive states on desktop and mobile layouts.

With the same [text files](../dev/matched_text.py), Python environment
and F00063 archive, run `make test verify` in this folder to verify the
saved output. To rebuild in an empty folder, run

```sh
make run OUT=/tmp/F69-copy
make verify OUT=/tmp/F69-copy
make page OUT=/tmp/F69-copy
```
