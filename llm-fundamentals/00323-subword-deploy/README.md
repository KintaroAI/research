# F323 · Does stronger copying change the next prediction?

**Complete · Full read passed, selective read missed**
· [Plan](../tasks/00311-subword-deploy.md)
· [Study](../dev/subword_deploy.py)
· [Tests](../dev/test_subword_deploy.py)
· [Audit](../dev/audit323.py)
· Code `45a81d56` · `exp/00323`
· [Results](/home/user/data/research/llm-fundamentals/exp_00323/001_deploy/verified.json)

**Opening all eight summaries recovered 372 of 512 name changes,
versus 374 with the original text.** With the same two passages
chosen by the earlier search, the improved copier scored only
146. Providing the correct location raised that to 414. The
model can use the recovered content. Finding it is the larger
remaining problem on this test.

## Change the writer and keep the addresses

Use the frozen [F258 language model](../00258-subword-dense/README.md),
the [F293](../00293-subword-prefix/README.md) open histories and
the original [F301](../00301-subword-retrieve/README.md) choices.
Write each of eight earlier 64-ID passages into a root, discard
the input and children, and expand back to text. Preserve the
last 32 subwords. Every writer receives the same text, selections
and chronological order. No more training.

Each of 512 pairs differs at just one earlier name. Count one
success when each version prefers the corresponding name over
the other. Each name occupies a single ID. Separately predict
32 next tokens in each of 2,048 stories, giving only earlier true
targets. Lower bits are better.

| Earlier blocks read | Exact text | [Mean](../00263-subword-recursion/README.md) | [Eight](../00314-subword-dose/README.md) | [Dual](../00320-subword-tworeaders/README.md) |
|---|---:|---:|---:|---:|
| All eight | 374 | 333 | 372 | 372 |
| Two selected by F301 Both | 149 | 135 | 146 | 148 |
| Two most recent | 127 | 121 | 127 | 127 |
| Correct location and one other | 416 | 380 | 414 | 416 |

| Bits per story target | Exact text | Mean | Eight | Dual |
|---|---:|---:|---:|---:|
| All eight | 1.9565 | 1.9647 | 1.9582 | 1.9580 |
| Two selected by F301 Both | 2.1042 | 2.1096 | 2.1055 | 2.1052 |
| Two most recent | 1.9642 | 1.9721 | 1.9657 | 1.9657 |

The supplied location uses the test label. It includes the cue
and the latest remaining block. Its advantage even over full
text shows that giving the answer location and removing other
context can simplify the decision. All exact text rows come
from F301. The original F301 Both decoder got 127 wins with
its own two selected blocks. Here we reuse Both only to choose
locations, then read the newer models' messages.

## All blocks pass

Eight improved on Mean by 7.62 percentage points [4.49, 10.94].
It trailed full text by 0.39 points [−1.17, +0.39] and cost
0.00162 more bits per target [0.00088, 0.00249]. These passed
the three criteria. Eight retained 371 of the full reader's
374 wins, adding one. It restored both actual cue IDs on 504
pairs, compared with Mean's 492 and Dual's 507. Across each
edited pair, 30 Eight passages had changes outside the cue
position compared with 140 for Mean and 32 for Dual.

## Two selected blocks miss

Both used the last 16 subwords as its query. The selected blocks
contained the clue under both edits on 166 pairs. On 162 of those
Eight also restored both names. Selections differed across edits
on 23 pairs, including nine wins. Keeping only wins with identical
addresses, both correct cue IDs and a successful full reader left
124.

Against two recent **exact** blocks, Eight gained 3.71 points
[−0.39, +8.01] on names and cost 0.14126 more bits per target
[0.12825, 0.15447]. Neither requirement passed. Against the old
F301 Both readout at the identical addresses, it improved by
3.71 points [2.15, 5.47] and saved 0.00690 bits [0.00429,
0.00960]. The baselines have identical win totals and different
successes on individual pairs. Intervals use 5,000 paired draws
of histories or name pairs. This is one adaptive open panel.

## Costs and controls

Eight stored roots cost 8,192 bytes plus the 56-byte tail
and any separate index. All 544 original IDs take 952 bytes
tightly packed. Opening all roots gives no reduction in reader
positions. Two blocks give 160 positions. This study reused
addresses and precomputed all openings for comparison. It
does not measure end-to-end search speed.

Four tests, causality, F293 reference outputs, unchanged models,
reversed packet reads, fresh GPU replay, independent CPU recount
and the shared suites passed. Next keep a protected suffix and
ask whether remote lookup helps at an equal reader budget.

## Reproduce

Use the [archived inputs](Makefile) and a new output directory.
The closed exam stayed sealed.

```sh
export OUT=$(mktemp -d) CUDA_VISIBLE_DEVICES=1
make test preflight
```

Check [requirements](../tasks/00311-subword-deploy.json), then run

```sh
make run verify
cmp "$OUT/scores.json" "$OUT/verified.json"
```
