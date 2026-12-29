# F219 · Reopen raw keys in a Transformer trained on the hierarchy

**Passed on explicit requests** · [Design](../tasks/00207-native-retry.md)
· [Code](../dev/native_retry.py) · [Tests](../dev/test_native_retry.py)
· [Independent audit](../dev/audit219.py) · Source `3d467cf9` · `exp/00219`
· [Verified records](/home/user/data/research/llm-fundamentals/exp_00219/001_retry/verified.json)

**Four exact queries at the right time raised native Key from
13 and 14 correct medium pairs to 90 and 89.** Reopening just
the final layer gave the strongest diagnostic result, **110 and
107**, and raised the probability of the correct name. The
all-layer version ranked the right names more often than Base
while assigning those names lower probabilities on average.

## How the request works

Freeze the [F202](../00202-branch-long/README.md) Key and Dense
models after 100,000 updates. Use FP32 and the native 8,192-byte
shape with right padding to preserve the empty slots of Key.
The stories themselves end inside 2,048 bytes. This distinction
matters for both the geometry and the claims about length.

* **Dense** has its own Dense-trained weights. **Base** uses the
  original Key read everywhere. Key has two representatives for
  each remote interval. The regular training never uses the
  full history as attention on those distant blocks.
* **Ask4** adds four exact queries in every layer, starting at
  the query immediately before the second spelling. For those
  queries replace the usual attention output before projection,
  using the raw keys and values of that layer's own trajectory.
  Later layers inherit the changes. The request supplies timing
  only. **Stale4** starts 64 bytes earlier, **Late4** one later.
* **Last4** changes only the final layer on those four queries.
  The lower representations are identical to Base.
  **WideLast4** restricts those final-layer reads to the last
  640 positions including the query. Every medium source is
  inside that range, every far source is outside.
* **KeyDense** uses Key weights with full attention in all
  layers at all positions, changing the entire computation.

## Results

Both choices of earlier name must favor the corresponding
complete spelling over the alternative. Score each letter from
the preceding logit, conditional on the previous candidate bytes.
Gaps are 256–511 and 640+ intervening bytes. Each bucket has
128 stories. Columns show starts 1461 / 1462. Initial, suffix
and the first differing letter are separately scored medium
pair counts. Shared initials contribute ties on the initial.

| Policy | Medium | Different initial /43 | Initial | Suffix | First differing | Far |
|---|---:|---:|---:|---:|---:|---:|
| Dense | 97 / 95 | 27 / 18 | 16 / 10 | 98 / 105 | 86 / 85 | 41 / 42 |
| Base | 13 / 14 | 7 / 12 | 5 / 7 | 17 / 12 | 10 / 10 | 17 / 10 |
| Ask4 | 90 / 89 | 28 / 27 | 22 / 17 | 91 / 91 | 104 / 93 | 26 / 22 |
| Stale4 | 14 / 15 | 8 / 12 | 6 / 8 | 17 / 13 | 11 / 11 | 16 / 9 |
| Late4 | 87 / 84 | 20 / 18 | 5 / 7 | 98 / 94 | 88 / 77 | 18 / 19 |
| Last4 | 110 / 107 | 28 / 31 | 17 / 19 | 116 / 109 | 99 / 94 | 56 / 52 |
| WideLast4 | 110 / 107 | 28 / 31 | 17 / 19 | 116 / 109 | 99 / 94 | 4 / 12 |
| KeyDense | 28 / 9 | 7 / 6 | 16 / 12 | 23 / 4 | 33 / 17 | 17 / 9 |

Ask4 reached 92.8% and 93.7% of Dense's medium counts, above
the 80% floor. Only 66 and 75 of those wins were shared with
Dense. The gains against Base were 60.16 and 58.59 percentage
points with lower 95% limits of 50.78 and 49.22. Against Stale4
the gains were 59.38 and 57.81 points with lower limits 50.00 and
48.44. All four lower bounds passed using 5,000 paired story draws.
The archive gives both distances, groups by shared initial and
every name pair. Of 85 shared-initial medium pairs, 78 use Lily
and Lucy.

### A ranking win can hide worse prediction

Mean negative log probabilities in bits per complete name and
its parts. Lower costs mean a higher geometric mean probability.
Competing bits is the cost of the alternative name in that
context.

| Policy | Medium correct | Initial bits | Suffix bits | Competing bits | Far correct |
|---|---:|---:|---:|---:|---:|
| Dense | 3.695 / 3.848 | 2.718 / 2.955 | 0.977 / 0.893 | 10.831 / 11.262 | 8.382 / 8.094 |
| Base | 5.100 / 4.992 | 2.687 / 2.630 | 2.413 / 2.362 | 5.932 / 5.921 | 6.804 / 6.947 |
| Ask4 | 9.391 / 7.515 | 5.339 / 4.151 | 4.052 / 3.364 | 16.233 / 13.761 | 21.364 / 21.989 |
| Stale4 | 5.107 / 4.961 | 2.679 / 2.623 | 2.428 / 2.338 | 5.945 / 5.897 | 6.775 / 6.896 |
| Late4 | 5.232 / 4.837 | 2.687 / 2.630 | 2.545 / 2.207 | 11.893 / 11.052 | 14.731 / 16.164 |
| Last4 | 2.455 / 2.371 | 2.090 / 1.987 | 0.365 / 0.384 | 8.185 / 8.018 | 5.705 / 5.632 |
| WideLast4 | 2.456 / 2.371 | 2.091 / 1.987 | 0.365 / 0.384 | 8.189 / 8.022 | 7.652 / 7.489 |
| KeyDense | 10.145 / 8.703 | 3.441 / 2.900 | 6.703 / 5.803 | 11.910 / 9.773 | 19.140 / 19.193 |

The final-layer request improved both ranking and the cost of the
correct spelling on these prompts. Ask4 lost 27 and 22 of Last4's
medium successes while gaining only seven and four. The 640-key
read matched the full Last4 **counts** at medium distance and lost
most far successes. This is consistent with direct access to the
specific source in the final layer. It does not establish which
keys caused each decision. Last4 was a diagnostic. Test it with
both mentions late in a real prefix and check ordinary text before
recommending a policy. [F217](../00217-prompt-shift/README.md)
showed a large position effect in different readers.

## Work

Each native layer and head allocates 2,195,456 score slots per
stream, 1,675,264 legal including 34,048 empty votes. The Key
tournament charges 7,936 leaf distances and 640 merge slots.
Retaining FP32 raw K/V costs 64 MiB for the four layers per row.
Dense allocates 67,108,864 entries with 33,558,528 legal.

Requests still compute the original path. The average added legal
scores per affected head and layer are shown for each gap.

| Policy | Layers | Allocated | Medium | Far |
|---|---:|---:|---:|---:|
| Ask4 | 4 | 32,768 | 1511.2 | 3464.1 |
| Stale4 | 4 | 32,768 | 1255.2 | 3208.1 |
| Late4 | 4 | 32,768 | 1515.2 | 3468.1 |
| Last4 | 1 | 32,768 | 1511.2 | 3464.1 |
| WideLast4 | 1 | 2,572 | 1504.6 | 2560.0 |

A fixed request adds linear work to the O(n log n) native read.
Using full-prefix requests everywhere would be quadratic. Single
warmed measurements on one 4090 cover all 1,024 padded sequences
per arm, including scoring. These do not measure generation speed.

| Policy | Seconds | Peak allocated MiB |
|---|---:|---:|
| Dense | 9.44 / 9.34 | 1017.7 / 1017.7 |
| Base | 3.81 / 3.79 | 901.7 / 901.7 |
| Ask4 | 4.53 / 4.51 | 1221.8 / 1221.8 |
| Stale4 | 4.53 / 4.50 | 1221.8 / 1221.8 |
| Late4 | 4.52 / 4.51 | 1221.8 / 1221.8 |
| Last4 | 3.99 / 3.97 | 1081.8 / 1081.8 |
| WideLast4 | 3.87 / 3.85 | 1081.8 / 1081.8 |
| KeyDense | 9.36 / 9.36 | 1017.7 / 1017.7 |

## Checks and limits

The original F202 medium scores and decisions reproduced exactly,
including those of the two models originally run on a 3090. Eight
dedicated CPU tests, causal edits, direct FP64 reads, reloaded
checkpoint scoring, the independent audit and the shared suite
passed. All arms use the same open prompts. No closed exam,
training, automatic request or free generation.

Use a 4090 with the archived F158 and F195 inputs and four
individual verified F202 checkpoints, including their fit logs.

```sh
work=$(mktemp -d)
make OUT="$work" test preflight
make OUT="$work" run verify audit
```
