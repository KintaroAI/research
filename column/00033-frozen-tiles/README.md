# c/00033 · Can a selector reuse a frozen pair?

**Complete · 2026-12-27** · Source `c/00033` · [Plan](../tasks/00024-frozen-tiles.md) · [Model](../dev/frozen_tiles.py) · [Verify](../dev/verify_frozen_tiles.py) · [Makefile](Makefile)

**The selector solved every new order on both seeds.** It reversed two
operations, repeated an operation and used a frozen pair before or after
another operation. When we replaced the first result with the result from
another tile, **all 1,536 answers followed the replacement**. We supplied
the symbol boundaries and the two pairs it could call. The experiment
leaves the discovery of those pairs open.

[Try the tile swap](/home/user/data/research/column/exp_00033/001_tiles/comparison.html) · [Scores](/home/user/data/research/column/exp_00033/001_tiles/summary.json) · [Lessons, links and predictions](/home/user/data/research/column/exp_00033/001_tiles/evidence.json)

In the viewer start with BAC. Follow the orange mark through reflection
and rotation. Select **Replace the first result**. The input stays fixed,
but the second operation now receives another tile. Compare MAC and AMC
to see the same two operations inside a frozen pair.

## What had to be learned?

[Column 7](../00007-composition-wiring/README.md) gave the learner a
task-specific operation between cells. Here the operations can be learned
separately. Can a single success bit after a sequence tell a selector how
to reuse those operations in a new order?

Each 6×6 grid has one mark (2) on random binary clutter. A turns the grid
90° clockwise. B mirrors it left to right. C reads the mark and lights
one of 36 buttons under a hidden random permutation of the positions.
Each skill gets 144 separate input and output examples. Every output site
keeps the input site and rule that agreed most often. Its 72 choices are
to copy any pixel or report whether that pixel is marked. All 108 winners
were unique and correct on every lesson in each seed.

Freeze the links. On 192 new tiles per seed, the individual operations and
the supplied ABC chain each passed 192/192. C and all full routes require
the exact one-hot button grid. Every route also reproduced the complete
tile immediately before the reader. We checked the skills again after
both selection stages with the same result.

## Learning the connections

Use three anonymous symbols x, y and z. The selector tries the six ways
to assign one distinct predictor to each. Rotate candidates every lesson.
Each gets one new tile per mark position on C, AC, BC, ABC and BBC. We
use operation names in the report. The selector receives the symbol
string and one bit after the final prediction. It updates one win count.
All 1,080 lessons per seed use fresh layouts.

| Seed | Symbols for A, B, C | Winning assignments for x, y, z | Wins out of 180 | Runner-up |
|---|---|---|---:|---:|
| 0 | y, z, x | C, A, B | 180 | 48 |
| 1 | x, z, y | A, C, B | 180 | 48 |

Only after passing the first two tests below did the selector get a
fourth symbol. We took the first two calls of the learned ABC and BBC
routes as frozen pairs AB and BB. On 72 new MC lessons per seed, the
correct pair AB won 36/36 and BB won 6/36. All old assignments stayed
fixed. M expands to two calls with the earlier links. The selector and the
direct control both solved all familiar routes on fresh tiles, including MC.

## Unseen strings

Counts below are **per seed**. Both seeds gave identical test counts.
Each stage used 192 new tiles, eight at each of 24 positions off the
diagonals. Those positions have distinct images under all eight symmetries
of the square. The two orders within a stage use the same tiles. Feedback
stops during each test. No tile crossed between stages or seeds, even
after reflecting or rotating it.

| Test | Expanded calls | Exact selector | Direct | Shuffled | Followed donor |
|---|---|---:|---:|---:|---:|
| BAC, reverse order | B A C | 192 | 0 | 0 | 192 |
| AAC, repeat rotation | A A C | 192 | 0 | 0 | 192 |
| MAC, pair first | A B A C | 192 | 0 | 0 | 192 |
| AMC, pair second | A A B C | 192 | 0 | 0 | 192 |

Shuffling exchanges A and B on the first two tests or the pair choices on
the last two, leaving the reader intact. For the intervention we kept the
same route but replaced the output of the first callable with that from
the next tile in cyclic order. On MAC that replaces the entire AB result.
Every donor had a different mark. Zero answers stayed with the original
tile. The first two routes also passed on the extension's new tiles.

**The direct control has an important limit.** It gets the same lessons
and the full button labels. It learns a separate 36-link map from original
tile to final answer for each complete training string. On a new string
the closest maps by edit distance vote with inverse distance weights.
Exact matches take precedence. For the plan's tie rule we used the order
of fitting the maps (C, AC, BC, ABC, BBC, MC). The individual training
trials themselves arrived in shuffled blocks.

On BAC, AAC and AMC the correct answer was missing from the entire
dictionary on every test. Even perfect retrieval could not help. MAC
is more informative. It is a new string, but AB followed by A produces
the same grid as B. The BC predictor supplied the right answer on every
MAC tile. It ranked fourth among the four calls and lost the vote.
BC was two edits away while AC and MC were each only one edit away.
Reordering equal distances could not make BC win.
The comparison establishes a benefit over this retrieval rule. A more
capable direct learner could use a different representation of order.

## What did it cost?

- **Prediction.** Each method used three primitive calls on BAC and AAC
  or four on MAC and AMC. A call writes 36 values. The selector looks
  up the three symbols. Direct ranks five strings in the first stage
  and six in the second, evaluating each chosen map on the original tile.
  This matches calls, with different lookup costs and no timing claim.
- **Training.** Per seed the isolated skills used 432 × 36 × 72 link
  comparisons. The selector spent 2,376 calls on six candidates and 216
  on the two pair candidates. Direct fit the five initial maps and one
  additional map using (1,080 + 144 + 72) × 36 × 72 comparisons. This
  includes the C demonstrations again. A and B produced tiles so they
  were ineligible as terminal button answers.
- **Storage.** The selector uses 108 frozen links plus its symbol lookup
  and pair references. Direct's terminal dictionary uses 180 links and
  grows to 216. MC duplicates the function of ABC.

## Scope and reproduction

The cue grammar supplies one operation per token and a shared grid
interface. The selector searches six assignments. Once it identifies
one, applying it at a new position is built into the decoder. M always
denoted the first candidate AB on both seeds. A constant first choice
would also pass that stage. The result establishes functional reuse of a
supplied grouping. It leaves open how to discover groups and whether a
new symbol can reliably select either pair. Counterbalance which pair is
useful before claiming that selection generalizes.

Run `make test`, then `make run OUT=/tmp/c33-fresh` with an empty path
and `make verify OUT=/tmp/c33-fresh`. CPU, Python 3.12.3, NumPy 2.4.2.
The separate verifier reconstructs the votes and geometry, checks the
uniqueness of learned links, compares every answer and verifies hashes.
It found 2,160 distinct tile symmetry classes per seed and none shared
across seeds. A second run reproduced every archived file byte for byte.
