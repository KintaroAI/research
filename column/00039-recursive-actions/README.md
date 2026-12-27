# c/00039 · Can learned groups become the next actions?

**Complete · 2026-12-27** · Source `c/00039` (`866bb361`) · [Plan](../tasks/00030-recursive-actions.md) · [Learner](../dev/recursive_actions.py) · [Reproduce](Makefile)

**Yes, when the new task respects the learned boundaries.** Reusing four
operations discovered in [C37](../00037-uneven-exploration/README.md)
gave 4,608/4,608 correct answers in two new contexts. Scoring the exact
same actions as individual rotations and reflections gave 2,688/4,608.
The simulator always chose its hidden span in whole learned actions. This
makes the group boundaries useful information.

[Inspect both histories and test a swap](/home/user/data/research/column/exp_00039/001_recursive/comparison.html) · [Scores](/home/user/data/research/column/exp_00039/001_recursive/summary.json) · [Trial archive](/home/user/data/research/column/exp_00039/001_recursive/evidence.json)

Try **seed 0, cue 5**. The target is a half turn in two calls. The learner
that retained boundaries chose qv. The first call expands to BA and the
second to AB. Together BAAB reflects, turns twice and reflects back,
leaving a half turn. The flat learner selected BB. Two reflections leave
the board unchanged. This mistake repeated on the other seed.

## What the learner had to infer

The 6×6 board has eight symmetries. The original skills A and B turn it
90° clockwise and mirror it left to right. C converts a mark's position
to a button. The four frozen C37 Pooled winners u, v, w and q implement
AAB, AB, AAA and BA, with the two-step sequences assigned
in different orders across seeds. We promoted the winners directly from
C37 to avoid mixing the memory restriction in [C38](../00038-limited-memory/README.md)
into this comparison.

Three nonidentity effects remain outside that four-action set. They are
A, B and the half turn AA. Only AA is absent from **both** action sets.
We crossed these effects with a hidden length of two or three calls, then
shuffled the six cue identities per seed. Each target has valid sequences
at its assigned length. No single promoted call solves any target.

Each seed supplies 1,280 random six-call paths shared by the six cues.
The explorer executes each path and reads a button. The simulator secretly
replaces one uniformly drawn span by the intended effect. Matching the
resulting button earns one bit of success. The mark lies off both diagonals,
so a different board symmetry changes the answer. The learner sees the
path, cue and bit. It receives neither the start nor the length.

- **Recursive** counts every contiguous window of the six calls.
- **Flat** expands those calls into 12–18 individual actions and removes
  all boundaries. Trials, boards and success bits are identical.
- **Shuffled** keeps the boundaries and randomly reassigns the bits within
  each cue offline. **Given** receives a valid target sequence.

The first three learners rank windows by Pearson correlation of occurrence
count with success, including overlapping occurrences and absences.
Equal lengths with identical frozen pixel permutations share counts.
A length is measured in the learner's own units. The highest ranked group
becomes one callable 36-link map. There is no gradient update or replay
of earlier training examples to adapt inherited skills.

## Discovery

Correct effects across six cues and two seeds are shown below. For Recursive
the same counts also recovered the hidden length. A primitive string's
length has no direct correspondence to the number of promoted calls.

| Trials per cue | Recursive / 12 | Flat / 12 | Shuffled / 12 |
|---|---:|---:|---:|
| 64 | 11 | 5 | 1 |
| 256 | 12 | 8 | 1 |
| 640 | 12 | 7 | 1 |
| 1,280 | 12 | 7 | 0 |

All final Recursive winners were unique by score. Equivalent strings can
implement the same winning map. The count measures correct length and
effect, leaving the actual placement of a hidden span unknown.

## Frozen transfer

Test each new map g alone before C, then in guC and wgC. Each seed reuses
192 unseen tiles across cues and contexts. No layout overlaps the earlier
archives, even after rotation or reflection. Transfer counts only the two
longer contexts. The half turns are a subset of those answers.

| Learner | Seed 0 / 2,304 | Seed 1 / 2,304 | Both / 4,608 | Half turns / 1,536 |
|---|---:|---:|---:|---:|
| Recursive | 2,304 | 2,304 | 4,608 | 1,536 |
| Flat | 1,536 | 1,152 | 2,688 | 768 |
| Shuffled | 0 | 0 | 0 | 0 |
| Given | 2,304 | 2,304 | 4,608 | 1,536 |

Recursive solved all 2,304 isolated gC answers. In all 6,912 cases
including isolation, the intermediate grid was exact. Replacing the
first internal step's output with that from the next tile made all
6,912 answers follow the donor. Compiled and unrolled outputs agreed.
The inherited maps stayed unchanged. Both seeds passed all planned
gates, including a lead over Flat on the half turn. Flat succeeded on
the three-call half turn on both seeds with AAAAAABB.

## Cost and limits

| Per cue, seed 0 / seed 1 | Recursive | Flat |
|---|---:|---:|
| Windows examined | 26,880 / 26,880 | 155,205 / 153,378 |
| Distinct strings cached | 2,385 / 2,388 | 6,747 / 6,747 |
| Final score records | 44 / 44 | 70 / 70 |
| Actions before the reader | 7,680 / 7,680 | 19,245 / 19,124 |

The shared explorer used 6 × 1,280 × 7 calls per seed including C.
Expansion reproduces the same executions. There were 1,107 and 1,098
distinct six-call paths out of 4,096. After compilation, each longer
prediction costs two tile maps plus C for either learner. Discovery
compute differed. No wall-time comparison was made.

The task supplies exactly the segmentation used to generate credit.
Flat pools windows that can start inside one learned action and end
inside another. Even aligned spans of two calls may have different
primitive lengths and therefore split their statistics. Both effects
could explain the advantage. Only three effects and 384 distinct return
tiles were tested. Every square symmetry is expressible in at most
three primitive steps. This demonstrates one further use of discovered
actions. General hierarchical learning and increased capacity remain open.

## Verification

From this directory run `make test verify` on the original archive or
`make run verify OUT=/tmp/c39-fresh` with a new path. Keep the original
C33, C35, C36 and C37 archives under `~/data/research/column/`.
CPU Python 3.12.3 and NumPy 2.4.2. Three unit tests passed. The
[independent audit](../dev/verify_recursive_actions.py) checked the
archive, cue assignment, draw order, hidden starts, 15,360 success bits,
shuffles, 144 checkpoint selections, layouts and frozen predictions.
A repeat reproduced every output byte for byte. Chromium checked 144
viewer states at each of three widths. The closed exam stayed sealed.

**Next proposal.** Hold primitive actions and rewards fixed and give the
learner progressively less accurate boundaries. Include a control with
the same number of groups and the same group lengths rearranged. Then
check whether it can discover where to split actions for a new task.
