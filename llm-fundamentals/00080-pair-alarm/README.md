# F00080 · Can the pair's prediction errors warn when sharing might hurt?

**Complete · Both references failed · 2026-12-27** · [Plan](../tasks/00067-pair-alarm.md) · [Code](../dev/pair_alarm.py) · [Makefile](Makefile)

**Both alarms fired on the fourth excerpt of familiar Shakespeare.**
Both stayed below threshold on ordinary new stories. Both crossed it
after just three excerpts with a and e swapped. The earlier false alarm
rules out both reference lengths for deciding when to open another slot.

[Inspect the crossings](/home/user/data/research/llm-fundamentals/exp_00080/comparison.html) · [Decisions and margins](/home/user/data/research/llm-fundamentals/exp_00080/summary.json) · [Branch scores](/home/user/data/research/llm-fundamentals/exp_00080/losses.json)

Open **A familiar return** and step forward one row. The spike is
already over. **The spelling change** shows the later sustained error.
Switch to GS to see the case where that crossing was the first alarm.

## Why a familiar skill fired the alarm

SG learned normalized Shakespeare (S), then GPT-4 TinyStories (G).
During the first return to S, Saved beat Live on each of the first four
excerpts. The better forecast still averaged **2.85734 bits per
character**. The preceding 128 story excerpts averaged 2.05803 with
a population standard deviation of 0.23920. The recent average cleared
the threshold of 2.77561. A longer reference gave nearly the same result.

| SG return excerpt | Live | Saved | Recent four | 128 limit | 512 limit |
|---:|---:|---:|---:|---:|---:|
| 1 | 3.29433 | 2.86185 | 2.29528 | 2.78682 | 2.77221 |
| 2 | 2.78801 | 2.76546 | 2.46264 | 2.78376 | 2.76961 |
| 3 | 3.25526 | 2.82934 | 2.69937 | 2.77357 | 2.76942 |
| 4 | 3.28587 | 2.97269 | **2.85734** | 2.77561 | 2.77041 |
| 5 | 2.62971 | 2.31473 | 2.72056 | 2.81196 | 2.77826 |

The first alarm came at paired excerpt 6,132 with 2,044 return
excerpts left. No other return crossed. In GS the first returning
material was stories. The four-excerpt mean there was only 1.89223.
Choosing the lower of the two losses still leaves differences in how
hard the texts are to predict. A known skill can be harder than the
material that immediately preceded it.

## Gates and evidence

[F00064](../00064-local-split/README.md)'s Winner supplies 6,128
post-split excerpts of the second skill and 32 alternating visits of
64 excerpts. From this same ending we follow two separate continuations.
H has all 6,144 GPT-3.5 TinyStories excerpts from
[F00068](../00068-third-text/README.md). X has all 512 available
excerpts of the same stories with a and e exchanged from
[F00074](../00074-swapped-vowels/README.md). No history is reset
between segments of a path.

Each table entry is the maximum recent mean minus its threshold in
bits per character. Parentheses show the row of that peak within the
segment. The first crossing can be earlier than the peak.

| Order | Reference | Second skill | 32 visits | Natural H | Swapped X |
|---|---:|---:|---:|---:|---:|
| SG | 128 | −0.23906 (4,727) | **+0.08172 (4)** | −0.29840 (4,115) | +0.77183 (6) |
| GS | 128 | −0.17156 (2,352) | −0.27406 (68) | −0.24227 (4,115) | +0.73676 (5) |
| SG | 512 | −0.19568 (4,727) | **+0.08692 (4)** | −0.33005 (4,115) | +0.82880 (7) |
| GS | 512 | −0.19950 (3,592) | −0.29355 (68) | −0.28375 (4,115) | +0.82435 (7) |

The main gate required silence throughout the paired prefix and H
plus a first alarm by X row 16, in both orders. GS passed each main
comparison. SG failed before either continuation. The detector keeps
its first alarm. The later SG crossing below is diagnostic.

| Order | Reference | X rows over threshold | First mean | First threshold | First alarm on this path |
|---|---:|---:|---:|---:|---|
| SG | 128 | 3–11 | 3.19905 | 3.00084 | Visit 1, row 4 |
| GS | 128 | 3–11 | 3.28107 | 2.98791 | X row 3 |
| SG | 512 | 3–25 | 3.19905 | 3.03944 | Visit 1, row 4 |
| GS | 512 | 3–24 | 3.28107 | 2.99127 | X row 3 |

At X row 3 the four readings include one excerpt from the last
return and three swapped excerpts. There were 509 more X excerpts.
The isolated false crossing and longer stretches on X make persistence
worth testing separately. We kept the single-crossing rule unchanged.

Neither reference qualified for the stress stage on
[F00067](../00067-second-opening/README.md) and
[F00072](../00072-ordered-split/README.md). Those trajectories were
not scored by the detector. No clock was selected.

## What this measures

Each Transformer forecast before learning from its excerpt. The
[recording code](../dev/short_returns.py) converts each branch's losses
to bits and averages over 128 targets. The alarm receives the smaller
of those two averages only after the excerpt completes. This evidence
can inform a later decision. It cannot choose the current forecast.
No source, phase, text or probe score enters the detector.

Use the [F00035 raw comparison](../dev/memory_alarm.py). Fire when the
mean of the last four readings strictly exceeds the preceding disjoint
reference mean plus the larger of 0.10 and three population standard
deviations. The first eligible reading is 132 or 516. F00035 used
2,048 targets per update. The present observations are shorter and
the source models continue to learn. Overlapping windows share data.

We knew the transfer outcomes before choosing this diagnostic.
Ordinary H improved with at most 0.00750 earlier damage. X cost up
to 0.49628 and 0.39969 on earlier stories by update 512. The input
detector in [F00075](../00075-transfer-alarm/README.md) also fired on
ordinary H in this shuffle, with a different history. This study uses
one pair initialization per order. It changes no weights and cannot
establish whether a new slot would prevent damage.

## Verification

Use Python with NumPy and the F00064, F00068 and F00074 archives.
Run `make test run page verify OUT=/tmp/F80-copy` in a new directory
or `make test verify` to check the archived files. No GPU is needed.
All [eight tests](../dev/test_pair_alarm.py) passed. The
[independent recount](../dev/verify_pair_alarm.py) checked input
digests, Winner selections, return alignment, shared history and every
decision on 29,664 paired excerpts and 58,036 distinct windows. Its
maximum absolute difference from the rolling implementation was
1.78 × 10⁻¹⁵. The [offline viewer](../dev/pair_alarm.html.in) reproduced
all windows and crossings within 5.78 × 10⁻¹⁵, with 240 displayed states
checked and six layouts tested down to 320 pixels. The repeat from
archived inputs matched the scratch run byte for byte. The archive
passed SHA-256 checks and a fresh recount.
