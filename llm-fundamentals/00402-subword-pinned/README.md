# F402 · Knowing the last piece makes earlier order worth recovering

**Search passed. The cheaper walk missed its target.** [Plan](../tasks/00390-subword-pinned.md)
· [Checks](../tasks/00390-subword-pinned.json) · [Scoring](../dev/subword_pinned.py)
· [Ordering](../dev/pinned_probe.py) · [Tests](../dev/test_subword_pinned.py)
· [CPU audit](../dev/audit402.py)
· [Verified scores](/home/user/data/research/llm-fundamentals/exp_00402/001_pinned/verified.json)

Given the latest 16 subwords, the tree's directed links recovered
**71.15% of the remaining prediction benefit** of ordering seven
earlier pieces. Comparing all 5,040 possible orders saved **0.07425
bits per target** against leaving those seven shuffled. Search
got the entire order right in only 43.67% of stories.

A single choice among seven candidates for the previous piece got
**50.60%** of that saving. Continuing greedily backward raised this to
**66.03%**, below the 80% goal. For a 32-subword context, take the
best predecessor and the known last piece. With room for all 128,
keep the other pieces too. Adding six shuffled pieces to the selected
pair saved another **0.29961** bits per target.

## What each method knows

[F399](../00399-subword-ordercost/README.md) found that moving the
predicted final piece to the end accounted for 93.84% of Child's gain
over shuffling everything. Here **every method knows which piece is
last**. The challenge is to make better use of everything before it.

Reuse the same 3,840 open [F386](../00386-subword-confirm/README.md)
stories and [F390](../00390-subword-reassemble/README.md) Child scores.
Each story supplies eight touching pieces of 16 subwords at positions
80 through 207, counting from zero. The sorter gets directed link
scores between shuffled pieces and the final slot. It sees no earlier
positions, reader scores or targets. Only the True and TruePair
references use additional timestamps.

The frozen [F258](../00258-subword-dense/README.md) reader sees exact
text from the selected pieces. Score the real continuation at positions
208 through 239. Reveal earlier true targets as we go. Lower bits per
target mean better prediction.

| Prefix | Subwords | All 32 | First | Next 7 | Last 24 |
|---|---:|---:|---:|---:|---:|
| Latest · final piece alone | 16 | 2.93376 | 3.30412 | 3.13513 | 2.85960 |
| RandomPair · preceding shuffled piece and last | 32 | 2.79461 | 3.11877 | 2.94314 | 2.73778 |
| Pair · best immediate join and last | 32 | 2.75564 | 3.00579 | 2.87291 | 2.71101 |
| TruePair · last two in source order | 32 | 2.72578 | 2.92762 | 2.82367 | 2.68881 |
| TrueLast · shuffle seven, keep last fixed | 128 | 2.49360 | 2.74720 | 2.57132 | 2.46036 |
| OneJoin · same end as Pair, six shuffled before it | 128 | 2.45603 | 2.66134 | 2.49752 | 2.43537 |
| Walk · repeatedly prepend the best predecessor | 128 | 2.44457 | 2.65971 | 2.47585 | 2.42648 |
| Pin · move the known last to the end of F390's order | 128 | 2.45100 | 2.64958 | 2.49497 | 2.42991 |
| Search · maximize the seven joins with last fixed | 128 | 2.41935 | 2.58054 | 2.43523 | 2.40800 |
| True · all eight in source order | 128 | 2.38924 | 2.50947 | 2.38748 | 2.38474 |

## Ordering the same 128 subwords

Savings below compare each order with TrueLast. The intervals are
paired 95% story bootstrap intervals, using 5,000 draws and seed 4021.
The predecessor column counts correct choices immediately before
the known end. The next column counts exact eight-piece orders.

| Method | Correct predecessor | All eight correct | Bits saved [95% interval] | Share of True's saving |
|---|---:|---:|---:|---:|
| TrueLast | 567 | 0 | 0 | 0% |
| OneJoin | 2,373 | 5 | 0.03757 [0.03381, 0.04138] | 36.00% |
| Walk | 2,373 | 540 | 0.04903 [0.04400, 0.05394] | 46.98% |
| Pin | 1,668 | 1,057 | 0.04259 [0.03750, 0.04753] | 40.81% |
| Search | 2,909 | 1,677 | 0.07425 [0.06942, 0.07909] | 71.15% |
| True | 3,840 | 3,840 | 0.10436 [0.09957, 0.10915] | 100% |

Search passed the 0.010 threshold. Its gain exceeded one quarter of
True's by **0.04816 [0.04423, 0.05210]** bits. Constraining the search
from the start saved 0.03165 [0.02818, 0.03513] over Pin, which
applies the time hint after sorting. Search beat OneJoin by 0.03668
[0.03284, 0.04037] and Walk by 0.02522 [0.02152, 0.02887].

Walk saved more than 0.010 but its gain minus 80% of Search's was
**−0.01037 [−0.01377, −0.00696]**. The first greedy join fixed the
same two final pieces in OneJoin and Walk. Continuing the walk saved
another 0.01146 [0.00829, 0.01455].

## What the shorter read buys

All three two-piece methods improve on Latest. Their savings are
0.13915 [0.13238, 0.14626] for RandomPair, 0.17812 [0.17160, 0.18515]
for Pair and 0.20799 [0.20119, 0.21513] for TruePair. At fixed length,
Pair chose the correct predecessor 61.80% of the time and saved
**0.03897 [0.03104, 0.04676]** over RandomPair. Knowing the correct
predecessor saved another 0.02986 [0.02442, 0.03540].

Increasing the context from Pair to OneJoin while keeping the same
two final pieces saved **0.29961 [0.29116, 0.30825]**. TrueLast saved
0.44016 [0.43035, 0.45071] over Latest and Search saved 0.51441
[0.50409, 0.52490]. These comparisons change reader length. Every
piece was already known to come from this short span of the same
story. Unrelated or distant history may behave differently.

## Work and limits

F390 precomputed 56 directed Child scores per story using
[F373](../00373-subword-scales/README.md)'s short-fragment model.
The table counts the distinct scores needed for each decision.
All decisions use the original integer scores. Ties favor the lowest
presentation slot or lexicographically earliest order. No ties occurred
in Search or in any step of Walk.

| Sorter | Distinct directed scores | Selection work per story |
|---|---:|---|
| Pair or OneJoin | 7 | One choice among seven |
| Walk | 28 | Seven choices among 7, 6, 5, 4, 3, 2, 1 |
| Search | 49 | 5,040 sums of seven joins each |
| Pin | 56 | Reuse F390's 40,320 sums of seven joins each and move one piece |
| Remaining references | 0 | Use presentation order or supplied timestamps |

Search never needs outgoing edges from the known last piece. The
independent verifier found the same optima using subset dynamic
programming. Both exact methods grow rapidly with piece count.
This study measures predictive value on one reused open panel.
It does not measure end-to-end speed, retrieval from a large bank,
free generation or recovery from summaries alone.

## Verification and reproduction

Use source `00b919fe` and the [Makefile](Makefile) with the F257, F258,
F386, F390 and F399 archives. Six tests and all eight setup checks passed.
Qualification checked 30,720 pieces, rebuilt all F390 Child paths,
compared 32 constrained searches with an independent optimizer and
reproduced the three F399 reference costs on 32 stories. The archived
opportunity of 0.10436 cleared 0.02. Relabeling earlier ranks and
changing future tokens left all selectable prefixes unchanged. Altering
teacher-forced targets left the first distribution unchanged for 16,
32 and 128 subwords.

All prefixes were bound before reading targets. The frozen BF16 reader
on a 4090 took 6.09 seconds across all ten scoring calls, excluding
setup, search, saving and analysis. Peak reserved GPU memory was
394,264,576 bytes. All three F399 references matched exactly on the
full panel. Replay matched every array. The CPU audit recomputed every
order, checked 1,228,800 target costs from saved normalizers and target
logits, recomputed distributions for two complete stories per condition,
and verified all 19 paired intervals and both decisions. No training
or closed data.

```sh
export OUT=$(mktemp -d)
make test preflight
# Review setup.json and record admission before scoring.
make run verify
cmp "$OUT/scores.json" "$OUT/verified.json"
```
