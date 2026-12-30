# F235 · Can a summary carry a name beyond every direct read?

**Blocked at admission · Inconclusive** · [Design](../tasks/00223-deep-names.md)
· [Code](../dev/deep_names.py) · [Tests](../dev/test_deep_names.py)
· [Independent audit](../dev/audit235.py) · Source `d5ce6f13` · `exp/00235`
· [Measurements](/home/user/data/research/llm-fundamentals/exp_00235/001_deep/setup.json)

**Dense won 47 and 56 of 96 paired stories.** The minimum
was 48 on each start. The first start missed by one. We stopped
before comparing the compressed readers. This gives no result
for whether Recent can recover names beyond every direct read.

## Beyond the window

The [F234](../00234-forest-window/README.md) readers can use
individual entries for some distant names. This test places
every byte of the earlier spelling beyond those entries at
every answer query, in every layer. Intervening tokens can
still carry information forward through the network.

Use both frozen [F157](../00157-story-normalized-long/README.md)
Dense readers in FP32 on the RTX 3090 at 8,192 bytes. The planned comparison used
full attention to three policies with 29,589,504 legal attention
scores per head across the four layers. Each keeps the causal
part of the current 128-byte block and one full previous block
in the first three layers, four in the last. With n older blocks
there are 128 × bit_length(n) extra entries.

* Window takes the most recent exact entries the budget permits.
* Recent stores a binary forest of complete blocks and splits
  the newest splittable nodes first. Each visible node contributes
  128 ordered means.
* Fold128 groups older keys and values by age, assigning 128
  means to each band. Both summary policies weight means by
  the number of entries they represent.

Only the scorer knows where the tested words are. At the first
answer query, a byte of the earlier name shared its layer-four
entry with a group of size 2–32 in Recent, median 8, or 4–8
in Fold128, median 4. The same byte was absent from Window.
The checks covered 1,380 layer and query combinations including
the pilots, and all bytes of each name.

## Cases

After reserving 2,567,762 canonical documents from earlier
sources, scan TinyStories data25–48 in order. Exclude earlier
name templates and use [F158](../00158-normalized-name/README.md)
eligibility with at least 1,281 intervening bytes. All 24
shards together yielded 126 eligible stories. The registered
fallback gave 96 report stories, three per first-answer query
page, and eight disjoint pilots. The remaining 22 went unused.
No model scores enter selection.

F146 report rows 320–415 and 448–455 supply disjoint prefixes.
The marked first spellings begin at positions 901–5,236, the
answers at 2,589–6,579. Gaps range from 1,283 to 1,927 bytes
with median 1,427. Seven name pairs occur. Tom/Sam, Ben/Max and
Lily/Lucy account for 79 of 96 stories. Earlier prefix mentions
remain in 35 cases. A single answer crosses a page boundary.

For each first spelling, score each second spelling in full as
the sum of its next-byte log probabilities. Require both strict
preferences to follow the supplied name. The median effect is
half the change in log odds in bits. Costs are mean negative
log probabilities in bits per complete candidate.

## Dense setup measurements

| Start | Reader | Wins /96 | Reversed | Median effect | Matching bits | Swapped bits |
|---|---|---:|---:|---:|---:|---:|
| 1461 | Dense | 47 | 0 | 4.47 | 7.30 | 12.06 |
| 1462 | Dense | 56 | 0 | 4.94 | 6.00 | 11.38 |

Each page quartile contains 24 cases. Clear means neither
candidate occurs as a whole word in the added prefix, ignoring
case. Prior means at least one does. Retain both groups. This
breakdown cannot separate competing mentions from other
differences in story content.

| Start | Reader | Pages 20–27 | 28–35 | 36–43 | 44–51 | Clear /61 | Prior /35 |
|---|---|---:|---:|---:|---:|---:|---:|
| 1461 | Dense | 16 | 10 | 9 | 12 | 34 | 13 |
| 1462 | Dense | 14 | 11 | 16 | 15 | 36 | 20 |

## Admission and verification

The planned primary criterion was at least 80% of Dense's paired
win count and positive median spelling influence on both starts
for Recent. The separate comparison to Window also remains open.

| Setup check | Requirement | Observed |
|---|---|---|
| Reconstructed prompt variants | Zero errors | 0 / 416 |
| Duplicate or reserved documents and templates | Zero errors | 0 / 104 |
| Per-page count | Equal and at least two | 3 per page over 32 pages |
| Direct exposure | Zero errors | 0 / 1,380 layer queries |
| Oracle, reversed, fixed bias | 96 wins, 96 reversals, zero wins | Matched |
| Legal scores and memberships | Zero errors | 0 / 186 remote maps |
| Dense paired wins | At least 48 / 96 per start | **47 and 56** |
| Dense median influence | At least 1 bit per start | 4.47 and 4.94 bits |
| Earlier logits after editing future bytes | Maximum 1e−5 | 0 |
| Visible logit change on each edited pilot | Minimum 0.001 | 13.37 |
| Independent candidate reduction on pilots | Maximum 1e−6 bits | 8.73e−14 over 256 scores |

Four synthetic CPU tests passed. A separate CPU recount checked
the packed hashes, coverage for all source bytes, 768 saved Dense
candidate scores grouped into 192 paired decisions, effects,
costs, page and distractor subgroups, and each admission rule.
Only the paired win floor failed. The compressed readers saw the
eight pilots for checks. No main comparison, training or closed
exam access.

The earlier F228 result was pinned to SHA-256
`fb4411d088a10152a970659520d7613f72f4a3d54100bdbfd6c7c3866ff65489`.
The F235 setup SHA-256 is
`3727a9dcb085cbc6818e6dc68aa095662561b1d33ee31c476b18485125a1834f`.
The setup preserves original source hashes, positions and the
packed report SHA-256
`26f89241e358a7e69e036811ee21ff38bce7425a7788e8f1c5bd9946e0ee938e`.

A separate process reloaded both checkpoints and independently
rescored all Dense candidates. The counts matched and the largest
absolute discrepancy was 1.35e−13 bits. See the [control check](../dev/check_deep_control.py)
and its [measurement](/home/user/data/research/llm-fundamentals/exp_00235/001_deep/dense_audit.json).

## Reproduction

Use the archived F157, F158 and F228 outputs, F146 cache and
TinyStories JSON shards. Run from this directory on the RTX 3090.

```sh
export OUT=$(mktemp -d) CACHE=/tmp/tinystories-f146
make test prepare preflight
make check_control
```

Stop at the failed admission. Preserve the original fixture.
A useful next test would qualify a stronger Dense reader on
independent pilots before evaluating a new set of long gaps.
Do not select report stories on model performance.
