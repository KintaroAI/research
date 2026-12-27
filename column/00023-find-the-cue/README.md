# c/00023 · Discover which cue to follow

**Complete · 2026-12-27** · Source `c/00023` · [Plan](../tasks/00014-find-the-cue.md) · [Model](../dev/find_cue.py) · [Independent check](../dev/verify_find_cue.py) · [Makefile](Makefile)

**The learner picked the order of A and B in all four runs.** The misleading
E/F order came second every time. With both inputs visible, the selected
branches solved all 46,080 tests per seed. Hiding one input left the other
branch perfect. The extra check rejected both incomplete pairs and removed
one spurious dependence without changing overall accuracy.

[Try the marker orders](/home/user/data/research/column/exp_00023/001_find/comparison.html) · [All rankings and decisions](/home/user/data/research/column/exp_00023/001_find/summary.json) · [Trials, votes and frozen answers](/home/user/data/research/column/exp_00023/001_find/evidence.json)

In the viewer, press **Try the misleading pair**. Flip cell 6 while cell 1 is
on. Only the less selective model changes its answer. The true rule ignores
cell 6. Toggle H to change the answer the learner was trying to infer.

## What the learner had to find

[Column 19](../00019-stable-directions/README.md) could identify a branch after
seeing a complete lesson. [Column 22](../00022-cue-branches/README.md) supplied
the relevant cue pair and accepted a partial solution under shuffled credit.
Here every trial has the same six markers in a new order, six independent
fair bits and **one binary outcome** after prediction. The two rules are
interleaved. A single outcome can agree with both rules.

- When A precedes B, the result is one if cells 1 and 2 are both on.
- When B precedes A, the result is one unless cells 3 and 4 are both on.
- In the matched negative control, an independent hidden bit H replaces
  cell 2 in the first rule. The learner still sees the same six cells.

Each of the 15 possible marker comparisons activates one of two private banks.
A bank tries all 15 pairs of neighboring bits. A sender assigns a new symbol
to each new patch in discovery order. Each receiver predicts the majority
answer for its symbol. A tie uses the bank’s majority, then zero. One correctness
bit per prediction suffices to recover the outcome from the receiver’s guess.
The learner gets no indication of the correct order, direction or neighbors.

## Selection and validation

1. **Fit on 1,024 scenes.** Train all active receivers, including two
   one-input projections per spatial pair. Also fit 15 two-input receivers
   with no marker information. Freeze every dictionary and vote count.
2. **Rank on 256 fresh scenes.** In each direction, choose the pair with the
   most correct answers. Sum its score with the other direction’s winner to
   rank the marker pairs. Choose the best cue-free receiver separately.
   Ties go to the first pair in lexicographic order.
3. **Validate on 512 more scenes.** Use the split only if it scores at least
   four more correct answers than the cue-free winner. Otherwise deploy that
   winner. Compare accepting both directions of the split with requiring each
   pair to beat each of its one-input projections by four wins in its own
   direction. A declined pair uses its direction’s constant.

During fitting and ranking, E/F matches A/B with probability 7/8. We sample
uniformly given these two orders. They agreed on 1,140/1,280 scenes in seed
0 and 1,128/1,280 in seed 1. Validation uses uniform permutations, with 259
and 269 agreements out of 512. Both conditions use identical inputs per seed.

| Seed | Input 2 | A/B rank | E/F rank | Validation split | Cue-free | Net wins |
|---|---|---:|---:|---:|---:|---:|
| 0 | Visible | 256 | 241 | 512 | 354 | +158 |
| 1 | Visible | 256 | 236 | 512 | 336 | +176 |
| 0 | Hidden | 228 | 216 | 444 | 351 | +93 |
| 1 | Hidden | 232 | 226 | 444 | 335 | +109 |

No temporal winner or cue-free winner tied. Of 120 spatial contests inside
the branches, 17 had tied leaders. For the winning A/B split, only the two
hidden A-first contests tied, with 12 and 11 leaders respectively. Every
visible rule had a unique correct pair. Cell numbers here start at one.
The JSON stores zero-based addresses.

### Did both inputs help?

Each margin compares the pair with its stronger one-input projection on fresh
validation scenes. The test requires at least +4 in that direction.

| Seed | Input 2 | A-first cells | Pair vs one | Margin | B-first cells | Pair vs one | Margin |
|---|---|---|---:|---:|---|---:|---:|
| 0 | Visible | 1 + 2 | 260 vs 196 | +64 | 3 + 4 | 252 vs 187 | +65 |
| 1 | Visible | 1 + 2 | 276 vs 217 | +59 | 3 + 4 | 236 vs 182 | +54 |
| 0 | Hidden | 1 + 3 | 192 vs 192 | 0 | 3 + 4 | 252 vs 187 | +65 |
| 1 | Hidden | 1 + 6 | 208 vs 206 | +2 | 3 + 4 | 236 vs 182 | +54 |

The hidden A-first winner on seed 0 always predicted zero. On seed 1 it
predicted one when cell 1 was on and cell 6 was off. The extra check replaced
both pairs with zero. Without it both incomplete connections survived.

## Frozen tests and cue swaps

Each seed covers all 720 marker orders crossed with 64 visible rows and, in
the negative control, both values of H. Training gaps contain zero to four
blanks. Test gaps have lengths 9, 15, 21, 27 and 33 in sequence. The parser
ignores blanks by construction. These orders and rows may recur from training.
This is an exhaustive truth-table check under a changed cue distribution.

Both gates reached the same accuracy. With visible inputs, each direction
got 23,040/23,040. With H hidden, A first got 34,560/46,080 and B first
got 46,080/46,080. The 75% A-first ceiling follows from the hidden rule.
When cell 1 is off the answer is zero. When it is on either answer is equally
likely. Only the version checking both projections met the planned refusal
criterion on both seeds.

We paired already scored rows where A and B were neighboring markers,
ignoring blanks. Swapping them changes only one temporal comparison.
Count a success when **both** predictions are right.

| Condition | Required answers | Split only | Both checks |
|---|---|---:|---:|
| Visible, either seed | Different | 4,800/4,800 | 4,800/4,800 |
| Visible, either seed | Same | 2,880/2,880 | 2,880/2,880 |
| Hidden, seed 0 | Different | 8,640/9,600 | 8,640/9,600 |
| Hidden, seed 0 | Same | 2,880/5,760 | 2,880/5,760 |
| Hidden, seed 1 | Different | 7,680/9,600 | 8,640/9,600 |
| Hidden, seed 1 | Same | 3,840/5,760 | 2,880/5,760 |

The planned different-answer subset alone suggests a gain from 80% to 90%
on hidden seed 1. The complementary subset shows exactly 960 offsetting
losses. The benefit here is avoiding a useless input. The evidence for
rejecting a partial rule is limited to two seeds, one of which already
predicted the constant. In particular the +2 result is close to the cutoff.

## Costs, limits and reproduction

Each run instantiates 450 directional two-input receivers, 900 one-input
projections and 15 pooled receivers. Only one direction per marker pair
runs on each scene.

| Stage | Scenes | Two-bit symbols per scene | One-bit symbols per scene |
|---|---:|---:|---:|
| Fit | 1,024 | 240 | 450 |
| Rank | 256 | 240 | 0 |
| Validate | 512 | 2 | 2 |

That is 308,224 two-bit symbols, 461,824 one-bit symbols and 770,048
correctness bits per run. The 770,048 predictions draw on only 1,792 outcomes.
Deployment uses one temporal comparison and either one two-bit message or
a constant. The implementation explicitly supplies marker identities, trial
boundaries, order comparators, private banks and every candidate connection.
The useful wiring was selected within that search space. We did not test
sparse discovery, forgetting across sequential tasks or noisy labels.

Run `make test run verify OUT=/tmp/column23` here on a CPU with Python 3.10+
and the standard library. The [nine tests](../dev/test_find_cue.py) include
parity with Column 22’s symbols and votes. A separate implementation filtered
the trial histories, counted labels directly by patch and checked all 5,460
receivers and 552,960 frozen answers across both gates. Two runs gave identical
artifacts, including the [offline viewer](../dev/find_cue.html.in). The archive
includes `SHA256SUMS`.

A useful follow-up would cap how many temporal and spatial candidates may
send on a single scene. Compare accuracy per scene and per message with
the exhaustive search, especially when a convincing shortcut persists.
