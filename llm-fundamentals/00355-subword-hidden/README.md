# F355 · The reader's own state predicts better neighbors

**Negative on the 0.005-bit target · Small measured gain**
· [Plan](../tasks/00343-subword-hidden.md) · [Lookup](../dev/hidden_lookup.py)
· [Pilot and scoring](../dev/hidden_probe.py) · [Runner](../dev/subword_hidden.py)
· [Tests](../dev/test_subword_hidden.py) · [CPU recount](../dev/audit355.py)
· Source `8d5a99e1`

The pilot-selected memory saved **0.000893 bits per target ID**
(95% paired interval 0.000266–0.001605). That is about 0.038% of the
reader's loss. Even the upper bound falls well short of the required
0.005. Changing the search key made a much larger difference to the
neighbors themselves. The ten nearest records offered a correct
continuation vote **63.26%** of the time, up from **12.41%** with
a continuous Synopsis key.

## Keep the input fixed and change the key

Reopen [F349](../00349-subword-votes/README.md)'s 98,304 passages.
For each 16-ID record, store the ID immediately following it. Take
the frozen [F258](../00258-subword-dense/README.md) language model's
final 256 coordinates at the last observed position, after LayerNorm
and before vocabulary projection. Normalize each vector and scan
the whole bank by cosine. Resolve ties by original record position.

Use the same previous 16 IDs for each query, including earlier true
targets. The base reader still sees 96–120 IDs. It receives no extra
text. Mix its next-ID probabilities with the vote distribution at
a chosen share λ. Reserve all 512 pilot stories for the choice and
evaluate four targets on each of the other 8,192 stories. The store
comes from shard 49 and the queries from shard 41. Both partitions
were used in earlier open experiments.

### Ten uniform votes with a fixed 1% share

| Lookup | Any correct vote | Mean vote mass on the answer | Bits/ID |
|---|---:|---:|---:|
| Reader alone | — | — | 2.375893 |
| F349 continuous Synopsis | 12.41% | 1.51% | 2.388170 |
| F349 longest literal suffix | 49.40% | 21.75% | 2.378837 |
| Hidden state | 63.26% | 25.51% | 2.376791 |
| Hidden state, permuted values | 10.91% | 1.34% | 2.388524 |

Only 0.415% of the ten nearest positions overlapped between the
two vector searches. At this fixed weight, Hidden saved 0.011379
bits/ID versus Synopsis (0.010353–0.012444) and 0.002045 versus
literal matching (0.000801–0.003283). It still cost 0.000898 more
than the reader alone. The literal control used every match at the
longest observed suffix. The two vector methods used ten.

## Let the pilot choose or reject memory

Weight the top k next-ID votes by softmax of β times cosine. β = 0
gives equal votes. Minimize pilot loss in bits per ID, preferring
smaller λ, then k, then β on a tie. Each row uses the same 2,048
pilot targets.

| k | β | 0% | 0.1% | 0.5% | 1% | 2% | 5% | 10% | 20% |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 10 | 0 | 2.300552 | 2.300455 | 2.301223 | 2.302885 | 2.307061 | 2.322735 | 2.354465 | 2.431339 |
| 10 | 20 | 2.300552 | 2.300412 | 2.301017 | 2.302488 | 2.306294 | 2.320857 | 2.350774 | 2.424232 |
| 10 | 80 | 2.300552 | 2.300415 | 2.300821 | 2.302127 | 2.305810 | 2.320679 | 2.352007 | 2.430098 |
| 64 | 0 | 2.300552 | 2.300386 | 2.300840 | 2.302350 | 2.306539 | 2.322797 | 2.355606 | 2.434196 |
| 64 | 20 | 2.300552 | 2.300225 | 2.300260 | 2.301323 | 2.304638 | 2.318233 | 2.346544 | 2.415932 |
| 64 | 80 | 2.300552 | 2.300361 | 2.300536 | 2.301571 | 2.304766 | 2.318391 | 2.347879 | 2.422332 |
| 256 | 0 | 2.300552 | 2.300518 | 2.301169 | 2.302770 | 2.307103 | 2.324050 | 2.358710 | 2.442465 |
| 256 | 20 | 2.300552 | 2.300243 | **2.300132** | 2.300995 | 2.303996 | 2.316983 | 2.344651 | 2.413074 |
| 256 | 80 | 2.300552 | 2.300360 | 2.300531 | 2.301559 | 2.304736 | 2.318292 | 2.347647 | 2.421786 |

### Locked choices on 32,768 evaluation targets

| Policy | λ | Bits/ID | Savings vs reader (95% interval) | Savings vs permuted (95% interval) |
|---|---:|---:|---:|---:|
| 10 uniform | 0.1% | 2.375641 | 0.000253 (0.000056–0.000481) | 0.001382 (0.001120–0.001638) |
| Tuned, 256 at β = 20 | 0.5% | 2.375000 | 0.000893 (0.000266–0.001605) | 0.005917 (0.004865–0.006866) |

The tuned votes included the correct ID in 89.10% of queries and
assigned it 23.74% mean mass. With the same neighbors and shuffled
values these figures were 52.54% and 1.34%. The improvement over
permuted labels passed. The primary practical threshold was a saving
over the reader alone. The paired intervals keep each original quartet
of stories and all its targets together in 5,000 resamples. They
condition on one bank, one permutation and the pilot choices.

### Results by longest matching suffix

| Length in IDs | Count | Reader | 10 uniform, 0.1% | Tuned, 0.5% |
|---|---:|---:|---:|---:|
| 0–1 | 7,076 | 2.681180 | 2.680480 | 2.677245 |
| 2–3 | 18,035 | 2.446324 | 2.446076 | 2.446092 |
| 4–16 | 7,657 | 1.927882 | 1.928032 | 1.928240 |
| Exactly 16, included above | 2 | 3.938544 | 3.939750 | 3.942132 |

The shortest-match group accounts for 27.84 of the 29.28 total
bits saved. Longer matches already had lower reader loss. The pilot
did not select by suffix group. This pattern suggests testing a
query-dependent mixture on fresh stories. There were only two
exact repetitions.

### Fixed 1% diagnostics across all choices

| k | β | Bits/ID | Shuffled bits/ID | Saving vs reader (95% interval) |
|---:|---:|---:|---:|---:|
| 10 | 0 | 2.376791 | 2.388524 | −0.000898 (−0.001777 to +0.000056) |
| 10 | 20 | 2.375851 | 2.388657 | +0.000043 (−0.000924 to +0.001088) |
| 10 | 80 | 2.376056 | 2.389004 | −0.000162 (−0.001153 to +0.000897) |
| 64 | 0 | 2.376802 | 2.386928 | −0.000909 (−0.001744 to +0.000031) |
| 64 | 20 | 2.375103 | 2.387291 | +0.000790 (−0.000186 to +0.001832) |
| 64 | 80 | 2.375578 | 2.388782 | +0.000315 (−0.000708 to +0.001415) |
| 256 | 0 | 2.377726 | 2.386480 | −0.001833 (−0.002692 to −0.000838) |
| 256 | 20 | 2.375331 | 2.386848 | +0.000562 (−0.000363 to +0.001556) |
| 256 | 80 | 2.375553 | 2.388757 | +0.000341 (−0.000688 to +0.001438) |

## Cost and verification

The store takes 100,663,296 bytes of FP32 keys plus 196,608 bytes
of continuation IDs. One full query compares 98,304 vectors. The
CPU scan kept the best 256 at once for all vote rules, taking 27.97 s
for the 32,768 queries in one batched pass. These counts exclude
model weights, normalization, scratch buffers and the cost of computing
new keys. No compression or approximate search was tested here.

Five tests passed. Qualification checked story splits, exact stored
values, F349 mixtures and votes, causal perturbations, direct logits
from the saved states, self-neighbor recovery and damaged labels.
Reader predictions and costs matched F349 exactly. Replay reproduced
the score file byte for byte. An independent CPU recount checked all
full-scan ranks, vote weights, pilot decisions and paired intervals.
The closed exam stayed sealed.

Use the [Makefile](Makefile), NumPy 2.4.2 and PyTorch 2.10.0+cu128.
Inference used the source 4090 capped at 10% of device memory.
The 3090 results were read from F349's archive.

```sh
export OUT=$(mktemp -d)
make test preflight
```

Check the [requirements](../tasks/00343-subword-hidden.json) and
admit before scoring.

```sh
make run verify
cmp "$OUT/scores.json" "$OUT/verified.json"
```
