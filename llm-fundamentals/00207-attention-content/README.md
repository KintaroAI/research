# F207 · Does sorting by key similarity help?

**Negative on both starts** · [Plan](../tasks/00195-attention-content.md)
· [Stream](../dev/attention_content.py) · [Independent reader](../dev/attention_content_check.py)
· [Tests](../dev/test_attention_content.py) · Code `97fcb57a` · `exp/00207`
· [Verified data](/home/user/data/research/llm-fundamentals/exp_00207/001_content/verified.json)

Sorting similar keys preserved a deliberately constructed alternating
signal and beat random grouping on ordinary text. **Simply keeping
groups consecutive in time gave lower aggregate error on both report
starts.** The tail of the individual errors improved with sorting,
especially when we did all the sorting immediately.

## A fixed amount of history

Reuse the two [F203](../00203-attention-idle/README.md) Dense
checkpoints' recorded heads, 64 packet-end queries per head, all
16 heads, the same validation and report passages. Keep two packets
exact. Give each older binary root 16 votes with equal weight per
underlying record. Each head used 19,232 attention entries across
the 64 reads. For each completed packet of 128 pairs, keep K and V
together and split the widest key coordinate at the median. Repeat
on each half to depth four. At each binary merge reapply the same
procedure to just the 32 child representatives. These are local
splits with stable ties. No query selects the groups.

Time always reads consecutive means. Random permutes the groups'
inputs. Value uses the widest value coordinate. Key, Random and
Value serve up to eight older packets after every eight queries.
Until service the reader sees ordinary chronological means. Now
sorts keys immediately. Slow serves only six per gap.

## Measured errors

Lower is better. Entries give starts 1461 / 1462. Late pools the
last 33 queries of each head, 528 in total. Visible restricts every
arm to the same 416 queries with sorted roots exposed under Key.
P95 uses the late per-query relative errors.

| Arm | Late validation | Late report | Visible | P95 |
|---|---:|---:|---:|---:|
| Time | 0.2169 / 0.22498 | 0.20632 / 0.21617 | 0.21021 / 0.21987 | 0.72855 / 1.26575 |
| Random | 0.23789 / 0.24296 | 0.22633 / 0.2338 | 0.23503 / 0.24189 | 0.72697 / 1.24469 |
| Value | 0.23754 / 0.24281 | 0.22606 / 0.23341 | 0.23469 / 0.2414 | 0.71806 / 1.12768 |
| Key | 0.21967 / 0.2266 | 0.20944 / 0.21713 | 0.21411 / 0.22107 | 0.71397 / 1.06438 |
| Now | 0.21655 / 0.22533 | 0.21172 / 0.21718 | 0.21536 / 0.21956 | 0.63258 / 0.79761 |
| Slow | 0.21931 / 0.22599 | 0.20815 / 0.21701 | 0.2125 / 0.22093 | 0.71946 / 1.23301 |

| Arm | Layer 1 | Layer 2 | Layer 3 | Layer 4 |
|---|---:|---:|---:|---:|
| Time | 0.28799 / 0.23719 | 0.13224 / 0.14785 | 0.20176 / 0.21491 | 0.23646 / 0.2501 |
| Random | 0.29033 / 0.23801 | 0.17835 / 0.18439 | 0.21882 / 0.23108 | 0.25129 / 0.26375 |
| Value | 0.28384 / 0.22353 | 0.17831 / 0.1894 | 0.21836 / 0.23054 | 0.25184 / 0.26268 |
| Key | 0.26939 / 0.22058 | 0.1282 / 0.1395 | 0.20921 / 0.22075 | 0.24164 / 0.25222 |
| Now | 0.23427 / 0.18591 | 0.11527 / 0.12096 | 0.21609 / 0.22688 | 0.24952 / 0.25663 |
| Slow | 0.28134 / 0.23131 | 0.1328 / 0.14693 | 0.20521 / 0.21712 | 0.2387 / 0.25126 |

| Arm | Worst layer / head / position / relative error, 1461 | Worst, 1462 |
|---|---:|---:|
| Time | 1 / 4 / 8064 / 1.451 | 1 / 1 / 5248 / 2.169 |
| Random | 1 / 4 / 8064 / 1.372 | 1 / 1 / 5120 / 2.146 |
| Value | 1 / 4 / 8064 / 1.435 | 1 / 1 / 5120 / 2.146 |
| Key | 1 / 4 / 8064 / 1.497 | 1 / 1 / 5120 / 2.146 |
| Now | 1 / 4 / 6912 / 1.244 | 1 / 1 / 7424 / 1.78 |
| Slow | 1 / 4 / 8064 / 1.453 | 1 / 1 / 5248 / 2.169 |

| Arm | Peak bytes | Oldest pending age in packets | Foreground median, µs | P95, µs | Total maintenance, ms |
|---|---:|---:|---:|---:|---:|
| Time | 444992 | 0 | 163.63 / 162.04 | 206.74 / 201.72 | 0.0 |
| Random | 969280 | 7 | 163.12 / 162.49 | 203.54 / 202.75 | 7.15 / 7.14 |
| Value | 969280 | 7 | 163.91 / 163.01 | 204.32 / 203.07 | 17.42 / 17.37 |
| Key | 969280 | 7 | 163.53 / 163.2 | 203.44 / 203.09 | 17.41 / 17.43 |
| Now | 526912 | 0 | 384.15 / 394.27 | 738.51 / 772.03 | 0.0 |
| Slow | 1739328 | 19 | 164.5 / 163.08 | 204.63 / 203.36 | 17.46 / 17.44 |

Key needed a 3% reduction versus both Time and Random. Instead its
late error grew 1.51% and 0.44% versus Time. It also missed on
the visible subset. The P95 test passed on both starts.

## Cost of delaying the work

Data are per head. Times describe the CPU replay. Median Key service
took 2.21 and 2.22 ms per gap, about 1.64 times the foreground
burst. The peak includes the persistent K/V queue, provisional
and refined nodes and explicit reader workspace. It excludes
allocator and NumPy temporaries. Sorting uses bounded packet
scratch. A 128 × 2 × 64 double buffer occupies 131,072 bytes.
During a split the original packet, a permutation and its replacement
can coexist, plus coordinate ranges, order vectors and sort workspace.
The largest sort has 128 entries. Each stream processes 9,760
representatives across leaves and merges. Four rounds inspect
2,498,560 coordinate entries. A reference mergesort would use
at most 200,128 order comparisons. NumPy uses a stable sort whose
internal operations were not timed separately. Queue peaks and
the final drained errors are in the data. After draining, all
three key schedules agree exactly. Slow spends longer on
provisional means, which can improve the aggregate here.

## Checks and limits

Five unit tests, admission, a rerun and the shared suite passed.
The separate raw-range reader agreed within 6e−16 on all 6,240
reads per passage and start, including final drained answers.
Tied keys use the same 1e−10 numerical tolerance as other controls.
These are previously studied passages with frozen QKV. They tell us
about local head error. A different similarity metric, learned
index, end-to-end reader and novel text remain open.

```sh
work=$(mktemp -d)
make OUT="$work" test preflight
# Check admission before continuing.
make OUT="$work" run verify
```
