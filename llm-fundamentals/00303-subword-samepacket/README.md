# F303 · Can a nearby summary open its own story?

**Complete · Both passed** · [Plan](../tasks/00291-subword-samepacket.md)
· [Scoring](../dev/samepacket_probe.py) · [Study](../dev/subword_samepacket.py)
· [Tests](../dev/test_subword_samepacket.py) · [Audit](../dev/audit303.py)
· Source `7ec32958` · `exp/00303`
· [Results](/home/user/data/research/llm-fundamentals/exp_00303/001_samepacket/verified.json)
· [Examples](/home/user/data/research/llm-fundamentals/exp_00303/001_samepacket/neighbors.jsonl)

**Of 336 queries, the protected model selected a related animal in
167 and returned the correct snippet exactly in 150.** The strongest
search key found 203 partners but its own reader never returned a
whole snippet. Search and reconstruction can coexist in one root.

## Read only what was saved

Repeat [F290](../00290-subword-neighbors/README.md)'s four-way
task on 42 sets of eight unrelated stories. Pair cat with kitten,
dog with puppy, rabbit with bunny and horse with pony in both
directions. Use one saved 1,024-byte root per snippet. Produce a
search key from that root on demand. Decode the selected root
without the key or the query. No separate text or detail store.
All writers are frozen. Compare [F263](../00263-subword-recursion/README.md),
[F284](../00284-subword-adapt/README.md) and the two kinds of
reader practice from [F289](../00289-subword-preserve/README.md).

| Writer | Raw search | Search with projection | Exact read alone | Right choice and animal | Right choice and exact read | Also exact query |
|---|---:|---:|---:|---:|---:|---:|
| Mean | 23.21% | — | 89.29% | 23.21% | 19.94% | 17.26% |
| Next | 40.48% | 60.42% | 0% | 6.55% | 0% | 0% |
| Synopsis | 43.75% | 47.92% | 0% | 0.60% | 0% | 0% |
| Current | 29.76% | 50.30% | 88.99% | 50.00% | 45.83% | 40.48% |
| Both | 29.46% | 49.70% | 87.20% | 49.40% | 44.64% | 38.69% |

All rates include every query. Use projected search where available.
Both's address score had a 95% interval of 43.15–56.25% and dropped
to 28.57% when both markers were replaced by “pet”. In larger pools
of eligible galleries it gave 53.63% precision among the top five
neighbors. This is a repeated open test of four familiar word pairs.
The grouping can arise from word associations alone.

## What did the reader contribute?

Both recovered 99.07% of all subwords. It selected and opened the
right text 44.64% of the time [38.69, 50.89]. Uniform selection
with the same reader gave 21.80%. Swapping out a correct destination
for another candidate gave zero. The paired gain over uniform was
22.84 points [16.89, 28.79]. Selected stories were 2.68 points
more likely to be readable than average [−0.60, 5.65]. The joint
difference against Current was −1.19 points [−4.17, 1.79].
All use 5,000 paired resamples of whole galleries within orientation.

Encode the greedy text again and search a second time, still
scoring the original first read. Rewriting only queries, only
destinations and both changed 1.79%, 4.17% and 5.65% of votes.
Rewriting both gave 51.49% address accuracy, a change of +1.79
points [−0.60, 4.46], and left the joint result at 44.64%.

The single packet is large. Its 16 original IDs need just 28 bytes
packed directly. [F304](../00304-subword-compact/README.md) tests
a smaller packet on longer stories.

## Reproduce

Use the 4090 and the [listed archives](Makefile). Seven tests,
the known rankings, source erasure, donor delivery, fresh replay,
CPU recount and both shared suites passed. The closed exam stayed sealed.

```sh
export OUT=$(mktemp -d) CUDA_VISIBLE_DEVICES=1
make test preflight
```

Check [requirements](../tasks/00291-subword-samepacket.json), then run

```sh
make run verify
cmp "$OUT/scores.json" "$OUT/verified.json"
```
