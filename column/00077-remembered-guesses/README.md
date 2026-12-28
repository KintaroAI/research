# c/00077 · Should a remembered guess count as evidence?

**Complete · 2026-12-28** · Source `c/00077` (`89ffef46`) · [Plan](../tasks/00068-remembered-guesses.md) · [Model](../dev/remembered_guesses.py) · [Reproduce](Makefile)

**Let the first real observation replace each guess.** Guess
retained the entire 337-error benefit of one saved vote per
pattern on intact returns. When one entry changed, the archive
passed verification 26 times. Guess made **99 mistakes** on those
returns, versus 467 for a counted vote and 167 for starting empty.

**The gain came before any inputs were at risk.** Both methods
kept all 26 corrected pairs. Only the deliberate transfer of an
opposite rule reproduced the eviction problem from [C75](../00075-one-vote/README.md).
There, separating guesses from counts prevented 30 losses of
corrected leaders, including four on fresh layouts.

[Compare live predictions and revisions](/home/user/data/research/column/exp_00077/001_remembered_guesses/comparison.html) · [Summary](/home/user/data/research/column/exp_00077/001_remembered_guesses/summary.json) · [Histories](/home/user/data/research/column/exp_00077/001_remembered_guesses/evidence.json)

## Same starting priority

Use C75's 16 layouts and two fresh ones, 7701 and 7702. Each has
24 independent fair inputs and eight receivers. A uses adjacent
inputs on a ring, B shifts one position forward and C shifts two.
Each receiver gets one of the eight triples of XOR and XNOR in
shuffled order. Start on A and switch to B at 385. At 1,025
return to A intact, change one output of A or move to C. Score
each prediction before feedback through 1,536. No switch cue,
true address, rule label or probe outcome enters the learner.

After 128 scenes keep four inputs. Revise every 128 through
1,408. Protect a leader's inputs when all four patterns have
consistent reports for a two-input rule. Save the first such
leader with at least 32 reports when it errs, before updating.
A different trusted leader's first error replaces the next four
challengers with checks of the frozen parent. Each alarm clears
sender counts. Four matches reinstate the old inputs alongside
the second leader's. No check teaches the saved parent.

- **Addresses** starts with empty votes after verification.
- **One** starts with one counted vote of the saved sign per pattern.
- **Guess** uses the same sign until that pattern receives its
  first real report. From then on use observed counts alone, with
  ties predicting zero. Start reserve and counts at zero. Filled
  guesses count for ranking. Add four to age for selecting both
  leader and challenger while the ballot survives. This matches
  One's starting priority. Only observations determine consistency,
  penalties and protection.

All methods shared the same checks and acceptance decisions.
At the switch 101 receivers had archived A and 121 led with
exact B. All 97 in the overlap tested the parent on each branch.
One and Guess made the same initial choice of leader and
challenger on every installation.

## Intact and partial returns

Live errors across all 144 receivers. The first 32 scenes cover
4,608 answers and all 512 cover 73,728. Each final frozen test
has 36,864 fresh answers. Exact requires both correct inputs and
all four votes at the end.

| Branch | Method | First 8 | First 32 | First 128 | All 512 | Final test | Exact |
|---|---|---:|---:|---:|---:|---:|---:|
| Return | Guess | 485 | 1,091 | 3,279 | 8,878 | 2,466 | 125 |
| Return | One | 485 | 1,091 | 3,279 | 8,878 | 2,466 | 125 |
| Return | Addresses | 563 | 1,428 | 3,616 | 9,215 | 2,466 | 125 |
| Changed | Guess | 480 | 1,633 | 6,394 | 8,430 | 434 | 137 |
| Changed | One | 484 | 1,875 | 6,762 | 8,798 | 434 | 137 |
| Changed | Addresses | 494 | 1,701 | 6,462 | 8,498 | 434 | 137 |
| Novel | Guess | 596 | 2,186 | 8,716 | 22,191 | 4,184 | 111 |
| Novel | One | 595 | 2,186 | 8,720 | 22,195 | 4,184 | 111 |
| Novel | Addresses | 594 | 2,186 | 8,719 | 22,194 | 4,184 | 111 |

**Return.** All 97 archived rules under test passed four checks.
Guess and One chose identical leaders, challengers and
forecasts. Both made 295 errors on accepted cases and led
stably by update 12. Addresses made 632 and took up to 36 updates.
Guess beat Addresses on every layout, correcting 304 answers on
earlier layouts and 33 on fresh ones, spoiling none. Of those
337, 127 were corrections on untied votes. Substituting historical
majority for tied or demoted Guess votes over 512 scenes would
save 3,530 and add 3,603 errors.

**Changed.** Flip one entry, indexed by ascending input ID. Assign
each of the four possible flips twice per layout in shuffled order.
A correct archive misses the change if four independent checks
skip that pattern, with probability (3/4)⁴. This occurred on 25
of 85 earlier decisions and one of 12 fresh ones.

On all 26 acceptances the methods One and Guess agreed through
the first post-installation error on the altered pattern. Guess
then led on the next scene in **26 of 26** cases. One led in
**none**. Its first real vote on that pattern tied the saved
one and reduced its priority. Median time to lasting correct use
was 11 updates for Guess, 42 for One and 18 for Addresses.
Guess saved 368 live errors against One, spoiling none. It saved
83 and spoiled 15 against Addresses. The one fresh acceptance,
**7701, receiver 2**, made three errors with Guess, 19 with One
and four with Addresses.

By the revision at 1,152 both methods led correctly on all 26.
Only Guess qualified for protection. Both relevant inputs already
ranked in the top four in every case. Flipping one XOR or XNOR
entry gives each relevant input a marginal signal. This branch
shows faster repair with no opportunity to demonstrate prevention
of an eviction.

## Force the known hazard

On Return, verify with A as before, then substitute B's signs at
the same initial priority. **BorrowOne** counts them. **BorrowGuess**
uses them only until observed. Matching signs gave identical
histories to the corresponding controls on all 48 acceptances.
The 49 disagreements forced all four initial signs to be wrong.

| Conflicting acceptances | First 32 | All 512 | Final test | Exact at end | Evicted |
|---|---:|---:|---:|---:|---:|
| Guess | 144 | 144 | 0 | 49 | 0 |
| Addresses | 313 | 313 | 0 | 49 | 0 |
| BorrowGuess | 340 | 340 | 0 | 49 | 0 |
| BorrowOne | 762 | 6,702 | 1,231 | 39 | 30 |

Count each receiver once if a correct leader loses an input at
revision. At 1,152 BorrowOne led correctly in 40 cases, protected
none and lost 30 of those 40 pairs. Twenty recovered by the end.
BorrowGuess protected all 49, overriding the sender ranking 35
times. It reduced evictions from 26 to zero on earlier layouts
and four to zero on fresh ones. Each receiver paid exactly four
extra errors versus Guess. Even this limited cost exceeded
relearning by 27 errors in total on these conflicts.

Over all receivers BorrowGuess made 11 more mistakes in the
first eight scenes than BorrowOne. Over 512 scenes it corrected
6,416 predictions and spoiled 54. In **6502, receiver 6**, the
receiver using BorrowOne led correctly before revision and then
lost access to both inputs. It made 230 errors versus six with
BorrowGuess and seven with Addresses.

## Limits and checks

**Novel** falsely accepted the archive nine times in 97 decisions,
all on earlier layouts. Guess corrected 25 live forecasts versus
One and spoiled 21. It lost one on 6601 and two each on 6802 and
7502. Final errors tied. No fresh false acceptance tested this
risk. Only one fresh partial return activated recall. The planned
recommendation criteria passed within these limits. Keep guesses
separate in this clean task. How well the first report should be
trusted under noisy feedback remains open.

Each method used 24,576 pair calls, 270,336 sender updates and 88
rankings per layout and branch. After the peak of 276 pairs per
receiver, six stay active plus one possible archive of input IDs
and four signs. Borrowing holds four more signs during verification.
Guess uses existing table slots and a marker for the ranking offset.
Each branch displaced 388 challengers. In 87 decisions the parent
needed an input outside the four. [Training CPU](/home/user/data/research/column/exp_00077/001_remembered_guesses/cpu.json)
ran 44.34–45.31 seconds per method on all 54 streams and
15.00–15.30 seconds per borrowed method on 18.

Plan `3c42c47b` preceded source. CPU, Python 3.12.3, standard
library, open probes. Use `make run verify OUT=/tmp/c77-new` here
with pinned C75 as BASE and a fresh path. All 80 overlapping C75
runs reproduced. [57 tests](/home/user/data/research/column/exp_00077/tests-after.log)
passed. The [first audit](/home/user/data/research/column/exp_00077/verify.log)
overwrote a local variable holding the recorded receiver totals
with the changed truth bits. Commit `89ffef46` fixed the
[checker](../dev/check_remembered_guesses.py) alone.
[Self-review](/home/user/data/research/column/exp_00077/verified.log)
independently rebuilt 4,866,048 calls, 2,433,024 live and 4,460,544
frozen predictions, costs, revisions and decisions against the
original files. A [six-worker repeat](/home/user/data/research/column/exp_00077/compare.log)
matched four workers on evidence, summary and viewer byte for byte.
[Offline Chromium](/home/user/data/research/column/exp_00077/final-browser.log)
verified 6,912 selections at each of three widths.
[Totals](/home/user/data/research/column/exp_00077/metrics.log) · [Mechanism](/home/user/data/research/column/exp_00077/mechanism.log)
