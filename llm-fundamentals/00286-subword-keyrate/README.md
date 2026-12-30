# F286 · Can a short discrete key still find a story?

**Complete · 48-byte address passed** · [Plan](../tasks/00274-subword-keyrate.md)
· [Storage](../dev/keyrate_codec.py) · [Retrieval](../dev/keyrate_probe.py)
· [Study](../dev/subword_keyrate.py) · [Tests](../dev/test_subword_keyrate.py)
· [Audit](../dev/audit286.py) · Sources `e01f208d`, `75f544ef` · `exp/00286`
· [Results](/home/user/data/research/llm-fundamentals/exp_00286/001_keyrate/verified.json)

**A 48-byte key retained most of the 1,024-byte search result.
Random sign projections did at least as well by point estimate.**
These keys let a reader choose an address. It still needs the
text or another packet for details.

## Compare both ends through the same channel

Freeze [F284](../00284-subword-adapt/README.md)'s projected keys.
Subtract respective validation means from query and passage,
normalize, then store **both** inputs as actual packets. Fit one
4,096-entry vocabulary per chunk per slot on 32,768 unpaired
training vectors. An ID refers to its own chunk. Compare eight
clustering updates with the starting sampled centers and a
dictionary-free random sign sketch at the same bit count.

Score [F278](../00278-subword-expanded/README.md)'s 128 hard
and 512 random episodes. Average both directions with fractional
ties. The table uses Synopsis.

| Bytes | Fit hard pair | Sample hard pair | Sign hard pair | Fit hard four | Fit random four | Hard pair vote overlap with original |
|---|---:|---:|---:|---:|---:|---:|
| 1,024 original | 67.29% | — | — | 66.99% | 98.75% | 100% |
| 3 | 60.16% | 60.25% | 59.72% | 59.23% | 94.36% | 70.90% |
| 12 | 62.21% | 62.50% | 64.94% | 61.82% | 96.46% | 77.64% |
| 48 | 65.23% | 64.75% | 66.94% | 65.04% | 98.39% | 88.18% |

With 32 twelve-bit symbols, the hard-pair difference from original
was −2.05 points, paired 95% interval −4.30 to +0.20. The random
four-way difference was −0.37 [−0.66, −0.10]. Both cleared the
five-point tolerance. Hard pair scores reached 64.06% forward and
66.41% backward. The lower bound versus character trigrams was
+0.24 points. Against sampled centers it was −1.46 and against
signs it was −4.15. The two smaller Fit packets failed the paired
hard-rival requirement. Next started below the 60% threshold and
no rate passed.

At 48 bytes the within-gallery similarity correlation was 0.987
on hard and 0.984 on random. Each hard side had 512 different
packets for 512 entries. Even the three-byte keys had a 0.946
correlation on hard galleries but changed about 29% of the pair
vote mass. Small differences between close choices matter.

## Memory and limits

At 2,560 stored passages the 48-byte fitted index costs 4,317,184
bytes including a 4 MiB dictionary, against 2,621,440 bytes for
FP16. Equal size occurs around 4,298 passages. A million keys
would cost 52,194,304 bytes versus 1,024,000,000 for FP16. The
48-byte sketch costs 48,000,000 bytes and its projection adds
786,432 bytes. Count the two means separately at 8,192 bytes.
Exclude model, transient query, search structures and detail storage.
This is an exhaustive small-gallery search. It establishes neither
large-index latency nor a sufficient symbol vocabulary for generation.

## Reproduce

On a 4090 with the [listed archives](Makefile) available, use

```sh
export OUT=$(mktemp -d) CUDA_VISIBLE_DEVICES=1
make test preflight
```

Check [requirements](../tasks/00274-subword-keyrate.json), then run

```sh
make run verify
cmp "$OUT/scores.json" "$OUT/verified.json"
```

The independent recount initially looked up the control without
its rate suffix. After correcting that lookup, regenerated the
entire study. All raw hashes, metrics and verdicts matched the
first execution. Only the source binding changed. Seven tests,
replay, CPU recount and both shared suites passed.
