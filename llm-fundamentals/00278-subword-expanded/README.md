# F278 · Six open sources for synopsis matching

**Complete · Sample qualified** · [Plan](../tasks/00266-subword-expanded.md)
· [Runner](../dev/subword_expanded.py) · [Original rules](../tasks/00263-subword-synopsis.md)
· [Scoring](../dev/synopsis_gallery.py) · [Tests](../dev/test_subword_synopsis.py)
· [Audit](../dev/audit278.py) · Source `fdd18c84` · `exp/00278`
· [Data](/home/user/data/research/llm-fundamentals/exp_00278/001_expanded/verified.json)

**The larger pool supplies 128 hard episodes.** Character trigrams alone
won 61.04% of the closer two-way searches, including 60.33% of the subset
where even unstemmed content-word overlap was tied.

[F275](../00275-subword-synopsis/README.md) fell short with 56 of
64 hard groups. Add data33–35 to data30–32 and rerun the exact
filters, grouping, seeds and quotas. Of 84,749 candidates, 38,385
shared a visible 16-ID string with F257 training. After removing
16 repeated visible sequences we had 46,348 records and 230 complete
hard episodes before limiting the sample. Including four pilots per
split, 249 stories overlap F275. Keep these results separate.

The first 16 subwords of a TinyStories summary point to IDs 33–96
of the story. Each gallery shares hero, source and length band. In
a hard pair both queries have identical shared stems with both passages.

| Surface rule | Random four | Hard four | Hard pair | Exact-word pair |
|---|---:|---:|---:|---:|
| Word Jaccard | 93.48% | 54.65% | 57.18% | 53.74% |
| Shared stems | 98.66% | 50.00% | 50.00% | 50.00% |
| Shared content words | 97.61% | 52.60% | 53.12% | 50.00% |
| Stem Jaccard | 98.87% | 50.00% | 50.00% | 50.00% |
| Shared IDs | 91.59% | 52.01% | 55.66% | 53.89% |
| Weighted ID cosine | 97.49% | 53.91% | 55.76% | 52.69% |
| Character trigrams | 96.62% | 58.89% | 61.04% | 60.33% |

Two directions, 4,096 random decisions, 1,024 hard decisions including
668 in the exact-word subset. The 95% interval for trigrams against the
matched rival is 57.86–64.21% from 5,000 whole-episode resamples.

## Review before learned comparisons

One language-model reviewer used the [fixed preview](/home/user/data/research/llm-fundamentals/exp_00278/001_expanded/sample.txt)
and recorded [96 judgments](/home/user/data/research/llm-fundamentals/exp_00278/judge/review.md)
before consulting the key. It had background about F275 and aggregate
diagnostics. It saw all four queries together without enforcing a
permutation. It gave 48/48 random and 46.5/48 hard votes with half
credit on three ambiguous queries. The hard exact-word subset got
30.5/32. The knee injuries in hard 5 were indistinguishable. In
hard 9 the distinction between the tree falling and the boy falling
was visible. No extra character names stood out. This qualitative
check leaves all cases intact. It cannot establish a human ceiling.

## Reproduce

Use the [Makefile](Makefile), open F146 cache, TinyStories shards,
F235, F242, F257, F268 and F275 archives, NumPy 2.4.2 and tokenizers
0.22.2. The closed exam remained sealed.

```sh
export OUT=$(mktemp -d) CACHE=/tmp/tinystories-f146
make test preflight
```

Check the [requirements](../tasks/00266-subword-expanded.json).

```sh
make run verify
cmp "$OUT/scores.json" "$OUT/verified.json"
```

Rebuilding and independent audit covered all 2,592 documents and
129,596 distinct 16-ID strings. Both full shared suites, the CPU
controls and the separate preview recount passed.
