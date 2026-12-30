# F255 · Do the archived values matter?

**Negative for a keys-only archive on both starts** · [Plan](../tasks/00243-path-values.md)
· [Driver](../dev/path_values.py) · [Tests](../dev/test_path_values.py)
· [Independent audit](../dev/audit255.py) · Source `9cfad25f` · `exp/00255`
· [Verified scores](/home/user/data/research/llm-fundamentals/exp_00255/001_values/verified.json)

**Keep the archived values for now.** Using only the child keys
raised wins from 79 to 131 of 256 on both starts. Keeping the
matching child values raised wins to 203 and 199. The keys-only
reader recovered just 42–43% of that net gain, well below the
80% target.

Exchanging just the last two sibling values on each selected
path dropped the result to 50 and 30 wins. The correct pairing
between a high-scoring key and its value matters even at the
last split.

## Hold the paths fixed and vary the read

[F251](../00251-path-hit/README.md) located most of the gain
in paths whose initial intervals touched the earlier name.
Here all readers get only the prompt. No reader receives the
name address. Reuse the frozen F157 checkpoints and all 256
[F242](../00242-path-transfer/README.md) stories, plus eight
separate pilots. Use FP32 on the RTX 3090, 8,192 bytes and
Recent in the first three layers. Only the fourth-layer
queries needed for answer scores are computed.

**Base** reads the original Recent cover. As in
[F236](../00236-forest-paths/README.md), each query and head
selects its four highest dot products among pooled keys.
Follow each stronger child to an individual key, keeping every
sibling. Use the exact same selected paths in these four reads.

| Reader | Score of an exposed piece | Value of that piece |
|---|---|---|
| Key4 | Its own | Its own |
| KeysOnly | Its own | Original parent's mean |
| ValuesOnly | Original parent's score | Its own |
| Swap | Its own | Exchange only the two values at the last fork |

A piece of width `w` and score `s` contributes weight
`w × exp(s)` before normalization. With **ValuesOnly** the
pieces all have the same score as their parent. Their widths
sum to the parent's width, and their width-weighted mean value
equals the parent's value. The complete result must reproduce
Base up to rounding.

In **KeysOnly**, a high-scoring child can raise its entire
parent's weight. The vector voted for is still the original
parent mean. We can therefore sum all child weights back to
the corresponding parent slot and read only the original live
values. This is a direct test of whether changing the importance
of that mean explains the gain.

## Distant name choices

Each story has two possible first spellings and two complete
answers. Sum the causal byte log probabilities of each answer.
Both versions must strictly prefer the matching spelling to
win the pair. Rescues are cases Key4 wins and Base loses,
124 on start 1461 and 121 on 1462. Retained counts those same
cases won by the indicated reader. Gaps count intervening bytes.
Influence is the median half-change in spelling log odds, in bits.
Match / swap gives mean costs per complete spelling in bits.

| Start | Reader | Wins /256 | 800–1,023 /189 | 1,024–1,279 /67 | Retained | Influence | Match / swap |
|---|---|---:|---:|---:|---:|---:|---|
| 1461 | Base | 79 | 66 | 13 | 0 | 2.55 | 9.070 / 12.295 |
| 1461 | Key4 | 203 | 160 | 43 | 124 | 7.60 | 5.644 / 13.330 |
| 1461 | KeysOnly | 131 | 107 | 24 | 52 | 4.49 | 7.564 / 12.375 |
| 1461 | ValuesOnly | 79 | 66 | 13 | 0 | 2.55 | 9.070 / 12.295 |
| 1461 | Swap | 50 | 40 | 10 | 9 | 1.88 | 10.188 / 12.125 |
| 1462 | Base | 79 | 68 | 11 | 0 | 2.72 | 8.851 / 11.929 |
| 1462 | Key4 | 199 | 157 | 42 | 121 | 7.77 | 5.401 / 13.403 |
| 1462 | KeysOnly | 131 | 107 | 24 | 52 | 4.69 | 7.288 / 12.199 |
| 1462 | ValuesOnly | 79 | 68 | 11 | 0 | 2.72 | 8.851 / 11.929 |
| 1462 | Swap | 30 | 22 | 8 | 4 | 1.33 | 10.261 / 11.689 |

KeysOnly had to retain 80% on each of three measures. It
failed all three on both starts. The fourth criterion,
a positive lower bound on the win gain over Base, passed.

| Start | Net win gain retained | Same rescues retained | Matching-cost reduction retained |
|---|---|---|---|
| 1461 | 52 / 124 (41.9%) | 52 / 124 (41.9%) | 44.0% |
| 1462 | 52 / 120 (43.3%) | 52 / 121 (43.0%) | 45.3% |

The denominator differs on 1462 because Key4 also lost an
original Base win. KeysOnly retained every original Base win
on both starts.

Subtract the control from each reader. Gained / lost gives
the counts won only on one side of each comparison. Higher
win changes and lower matching costs are better. Brackets
give 95% percentile intervals over 5,000 paired whole-story
draws with NumPy seed 255.

| Start | Reader | Control | Gained / lost | Change in points | Cost change in bits |
|---|---|---|---|---|---|
| 1461 | Key4 | Base | 124 / 0 | +48.4 [+42.2, +54.7] | -3.426 [-3.682, -3.179] |
| 1461 | KeysOnly | Base | 52 / 0 | +20.3 [+15.6, +25.4] | -1.506 [-1.630, -1.385] |
| 1461 | KeysOnly | Key4 | 0 / 72 | -28.1 [-34.0, -22.7] | +1.920 [+1.753, +2.091] |
| 1461 | Swap | Base | 9 / 38 | -11.3 [-16.4, -6.2] | +1.118 [+0.888, +1.350] |
| 1461 | Swap | Key4 | 0 / 153 | -59.8 [-65.6, -53.5] | +4.544 [+4.234, +4.866] |
| 1462 | Key4 | Base | 121 / 1 | +46.9 [+40.6, +53.1] | -3.449 [-3.717, -3.191] |
| 1462 | KeysOnly | Base | 52 / 0 | +20.3 [+15.6, +25.4] | -1.563 [-1.694, -1.437] |
| 1462 | KeysOnly | Key4 | 1 / 69 | -26.6 [-32.0, -21.1] | +1.887 [+1.721, +2.057] |
| 1462 | Swap | Base | 4 / 53 | -19.1 [-24.6, -14.1] | +1.410 [+1.193, +1.649] |
| 1462 | Swap | Key4 | 0 / 169 | -66.0 [-71.9, -60.5] | +4.860 [+4.528, +5.211] |

ValuesOnly reproduced every Base pair decision. The largest
change in any complete spelling cost was below 0.000010 bits.
This confirms the normalization identity. With identical
per-byte scores the child values average back to the parent.

The local Swap control preserved the keys, scores and set of
values. Only the assignment between the two final singleton
values and their scores changed. The swapped reader lost 153
and 169 Key4 wins and gained none. It even fell below Base.
Some of Key4's benefit comes from the way child scores change
total attention on a parent. More of the gain in this task
requires access to the values associated with those scores.
These effects interact through the shared softmax and the
remaining nonlinear layers. The retained percentages describe
this intervention only.

The next storage test should compress the archived values while
preserving their association with individual keys. For example,
compare lower precision value storage against Key4 at unchanged
routing and verify every rescued case again.

## Storage implications

[F247's](../00247-path-stream/README.md) streaming FP32 layout
at 8K reserves 128 archive pages at the last layer. Each has
128 entries of 256 floats per key or value. This is 16 MiB
each for archived keys and values. The 106 written pages
contain 13.25 MiB of each. Active keys and values throughout
the model still need 8.75 MiB.

| Persistent allocation | Active | Reserved archive | Total |
|---|---:|---:|---:|
| Recent | 8.75 MiB | 0 | 8.75 MiB |
| Key4 | 8.75 MiB | 32 MiB | 40.75 MiB |
| KeysOnly proposal | 8.75 MiB | 16 MiB | 24.75 MiB |

This diagnostic holds both arrays. These are potential
persistent storage sizes only. Discovery still pays for all
four paths. Across 3,468 scored byte predictions per start
the four refined reads each require 1,309.14 and 1,309.51
active key scores per head, or 1,384.31 including padding,
with the same splits as F242. No speed or peak memory was
measured.

## Checks and reproduction

The [setup checks](../tasks/00243-path-values.json) confirmed
all 1,056 packed variants and verified every first spelling
byte was initially pooled at each answer query. F242's Dense
readers solved 178 and 206 pairs. We checked 3,712 pilot paths
and 80 direct FP64 attention readouts from raw slices. The
largest discrepancy was below 3.33e−7. The two ways to compute
KeysOnly differed by less than 1.02e−6. A CPU test poisoned all
backing values after retaining the live cover and recovered the
same KeysOnly result. Swapping siblings measurably changed pilot
attention. Suffix edits had no effect on earlier logits and
visible edits affected all policies.

Both native endpoints matched F242 on every paired decision
and within 0.000014 bits on all complete spelling costs.
A fresh process reloaded both starts and reproduced the five
scores per presentation with independent FP64 reductions
within 1e−6 bits. A separate CPU audit checked the decisions,
rescue identities, confidence intervals, budgets and controls.
All four CPU tests and both shared suites passed.

The prompts were open development cases. This tests one
final-layer read on small frozen models and a controlled
spelling task. No training, ordinary text evaluation or
closed exam was performed.

Use the [Makefile](Makefile), F157, F242 and F251 archives
and the original F146 cache. Set `CACHE` to the absolute cache
path, then run from this directory on the RTX 3090.

```sh
export CUDA_VISIBLE_DEVICES=0 OUT=$(mktemp -d)
make test preflight
```

Check admission before continuing in the same shell.

```sh
make run verify
cmp "$OUT/scores.json" "$OUT/verified.json"
```
