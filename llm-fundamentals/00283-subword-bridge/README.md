# F283 · Search keys from continuations and synopses

**Complete · Improved matching, missed lexical target** · [Plan](../tasks/00271-subword-bridge.md)
· [Training](../dev/subword_bridge.py) · [Metrics](../dev/bridge_probe.py)
· [Tests](../dev/test_subword_bridge.py) · [Audit](../dev/audit283.py)
· Source `8cf6901c` · `exp/00283`
· [Results](/home/user/data/research/llm-fundamentals/exp_00283/001_bridge/verified.json)

**Synopsis training improved matching against a close rival from
50.10% to 59.67%.** This beat the map learned from the next fragment
by 6.64 points. It fell short of the 60% threshold and the 61.04%
character trigram control. The evidence supports a better search
function over the same saved root when a second text describes the
story. It does not show that training on next fragments alone gives
the same neighbors.

## What learned

Freeze the entire [F263 Mean tree](../00263-subword-recursion/README.md)
and train one new shared projection per arm on [F281](../00281-subword-matched/README.md).
The same 262,144 passages appear eight times with the same order
across arms. Choose the true 16-ID continuation, a separate 16-ID
synopsis prefix or that synopsis shifted by one row inside a
same-name batch. Each 64-ID passage and 16-ID query is represented
by two 256-wide FP16 slots. The projection is a 512→512→512 MLP
with the [F277](../00277-subword-contrast/README.md) symmetric
contrast loss and 256 choices. Only query and passage messages
enter the fit. Batch composition uses the hero named in the synopsis
even for the Next arm. Negatives repeat across epochs.

| Map | Held next | Held synopsis | Random four | Hard four | Hard rival | Exact-word rival |
|---|---:|---:|---:|---:|---:|---:|
| Original root | — | — | 33.28% | 28.91% | 50.10% | 50.15% |
| Shift | 26.53% | 26.21% | 24.98% | 25.10% | 49.71% | 46.71% |
| Next | 87.93% | 62.17% | 65.38% | 41.60% | 53.03% | 52.84% |
| Synopsis | 63.44% | 90.92% | 92.14% | 56.54% | 59.67% | 58.38% |
| F258 contextual | — | — | 93.46% | 59.18% | 61.82% | 60.33% |
| Character trigrams | — | — | 96.62% | 58.89% | 61.04% | 60.33% |

Held columns are four-way choices on 4,096 reserved rows from the
original text training set. Count cosine on IDs scored 52.06% and
78.60%. The other columns use the [F278](../00278-subword-expanded/README.md)
open gallery and [F276](../00276-subword-open/README.md) setup.
Overlap filtering removed visible 16-ID strings. Shorter stock
phrases and familiar plots remain. We reused these probes.

## Paired evidence

The primary centered score was 58.79% forward and 60.55% in reverse.
Across 1,024 decisions the interval was 56.84–62.60%. The uncentered
diagnostic reached 60.16% and rotating passages gave 46.29%. Keep
the registered centered result. Use 5,000 whole-episode draws on
128 matched groups. The 668 exact-word decisions overlap these.

| Synopsis minus | Difference in points | Paired 95% interval |
|---|---:|---:|
| Original root | +9.57 | +5.18 to +13.96 |
| Shift | +9.96 | +5.18 to +14.84 |
| Next | +6.64 | +3.61 to +9.77 |
| Trigrams | −1.37 | −5.18 to +2.39 |
| F258 contextual mean | −2.15 | −6.05 to +1.56 |

## What comes back when opening the chosen address?

All 512 hard queries and all 512 hard passage keys remained distinct
in each arm. Across the two fields Synopsis variance was 1.87–1.88
and participation ratio about 18.4. Even Shift stayed above the
0.001 variance floor, though at only 0.032–0.067. The retrieval
key can be recomputed. Caching it costs another 1,024 bytes beside
the original 1,024-byte detail packet.

Using the frozen decoder, 56.15% of target texts were exactly
recoverable if given the correct address. Uniform rival choice
would give 28.08% for both a correct selection and exact opening.
Raw got 28.81%, Shift 26.86%, Next 29.88% and Synopsis **34.08%**
(34.57% forward, 33.59% reverse). Synopsis gained 6.01 points
over uniform [3.95, 8.11]. Counting every selected output,
including wrong addresses, 62.41% of IDs matched the true target.
The next question is what happens to this detail when the writer
learns too.

## Reproduce

Use the [Makefile](Makefile), F257, F263, F276, F278 and F281 archives,
PyTorch 2.10.0+cu128, NumPy 2.4.2 and tokenizers 0.22.2. On the shared
4090, encoding took 214 seconds and training the three maps took 131.
The closed exam stayed sealed.

```sh
export OUT=$(mktemp -d) CUDA_VISIBLE_DEVICES=1
make test preflight
```

Check the [requirements](../tasks/00271-subword-bridge.json).

```sh
make run verify
cmp "$OUT/scores.json" "$OUT/verified.json"
```

Nine CPU tests, preflight, both shared suites, fresh cache-hash
and packet regeneration, score replay and independent recount passed.
