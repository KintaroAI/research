# F293 · Can a frozen language model use the summaries directly?

**Complete · All four direct prefixes failed**
· [Plan](../tasks/00281-subword-prefix.md)
· [Adapter](../dev/prefix_adapter.py) · [Metrics](../dev/prefix_probe.py)
· [Study](../dev/subword_prefix.py) · [Tests](../dev/test_subword_prefix.py)
· [Audit](../dev/audit293.py) · Sources `ec9df769`, `248d89a8` · `exp/00293`
· [Results](/home/user/data/research/llm-fundamentals/exp_00293/001_prefix/verified.json)

**The F263 packet changed on every one of 512 name edits.
The direct reader followed zero edits correctly in both directions.
Unpacking the same packets to text first gave 333 successes.**

## One source, two paths

Divide 512 older subwords into eight spans. Feed two adapted
positions for each span, then the 32 newest real IDs, to frozen
[F258](../00258-subword-dense/README.md). Train a separate
two-layer adapter for each input type for 8,192 updates, each using
the same 131,072 starting points eight times. The objective predicts
32 subsequent subwords, using the preceding true tokens only.
The text reader and writers stay fixed. Evaluate the final weights
on 2,048 open text cases and separately on the original 512 paired
name probes cropped to this window.

Mean uses [F263](../00263-subword-recursion/README.md)'s continuous
roots. Hybrid reads the actual 96-byte [F280](../00280-subword-trits/README.md)
root. Pool averages word embeddings in 32-ID groups. Synopsis
uses projected [F284](../00284-subword-adapt/README.md) search keys.
Open decodes the entire 512 older IDs to text without an adapter.
Recent spends the same 48 reader positions as a direct prefix on
real text. Packed spends the same 824 bytes as Hybrid plus its tail
on 470 real IDs at 14 bits each, rounded up to bytes.

| Input | Initial positions | Bits per target ↓ | Top choice | Paired wins / 512 | Shared wins with Full / 374 |
|---|---:|---:|---:|---:|---:|
| Full text | 544 | 1.9565 | 65.36% | 374 | 374 |
| Tail only | 32 | 2.1696 | 62.58% | 0 | 0 |
| Recent | 48 | 2.0843 | 63.78% | 0 | 0 |
| Packed | 470 | 1.9562 | 65.31% | 372 | 371 |
| Mean | 48 | 2.1619 | 62.73% | 0 | 0 |
| Hybrid | 48 | 2.1819 | 62.50% | 5 | 4 |
| Pool | 48 | 2.1486 | 62.89% | 0 | 0 |
| Synopsis | 48 | 2.1562 | 62.77% | 31 | 31 |
| Mean Open | 544 | 1.9647 | 65.23% | 333 | 319 |
| Hybrid Open | 544 | 2.0185 | 64.53% | 210 | 199 |

A paired win requires preferring the correct name under **both**
edits to an earlier cue. The two 32-ID tails are identical.
Mean Open recovered the edited cue itself 97.85% of the time,
Hybrid Open 76.07%. The median name effect was 7.42 bits for Full,
6.40 for Mean Open, zero for direct Mean and 0.07 for Synopsis.

Direct Mean saved 0.0076 bits per target versus Tail and 0.0033
versus messages from another passage. It cost 0.0776 bits more
than Recent, paired 95% interval 0.0711 to 0.0844. Pool was the
best direct path on natural loss, yet still trailed Recent.
Opening a message uses the full reader budget. The 1,024-byte
messages plus the tail also require 8,248 bytes for one history.
Full text needs 952. Weights, write cost and scratch are excluded.

These findings apply to this frozen reader and this adapter.
They leave open whether a jointly trained model could use a short
prefix more effectively. [F301](../00301-subword-retrieve/README.md)
asks whether selecting a few spans to read as text is useful.

## Reproduce

Use the 4090 with [listed prerequisites](Makefile). A missing timing
import stopped the initial run before fitting. Corrected the import,
reran preflight and kept the failure log. Six tests, regeneration
of all training cache digests, full readout replay, independent
CPU recount and both shared suites passed. The closed exam stayed sealed.

```sh
export OUT=$(mktemp -d) CUDA_VISIBLE_DEVICES=1
make test preflight
```

Check [requirements](../tasks/00281-subword-prefix.json), then run

```sh
make run verify
cmp "$OUT/scores.json" "$OUT/verified.json"
```
