# c/00029 · Can a fast local warning protect a slow truth table?

**Complete · 2026-12-27** · Source `c/00029` · [Plan](../tasks/00020-error-reserve.md) · [Model](../dev/error_reserve.py) · [Makefile](Makefile)

**Reserve recovered from a broken shortcut in 4–12 updates, compared
with 57–153 for Votes. It failed the total-error limit in one run.**
A single bad bit early in that run pushed a useful pair below zero.
Four observations would restore it, but collecting them took 126 scenes.
On the same pair later, a bad bit left enough evidence for it to continue
leading.

[Follow the pair across time](/home/user/data/research/column/exp_00029/001_reserve/comparison.html) · [Scores and choices](/home/user/data/research/column/exp_00029/001_reserve/summary.json) · [Messages and tests](/home/user/data/research/column/exp_00029/001_reserve/evidence.json)

Select **A bad bit at 43** and step with **Pair update**. Then select
**A bad bit at 1,278** and step to **First warning after shift**. The
viewer shows both learners' counts and the balance of the selected
receiver, including observations from its turns as a challenger.

## Two decisions from the same counts

Six markers appear in varying order with gaps. A before B calls for AND
of visible bits 1 and 2, B before A for NAND of bits 3 and 4. Six fair
bits are visible. In the negative control a hidden independent bit
replaces input 2 in the target. For the first 1,280 scenes E/F agrees
with A/B either with probability 7/8 or always. The final 512 use
uniform orders. Seeds 0 and 1 each have a clean run and a run with
18 fixed feedback flips. Every reported error uses the true target.

**Votes** from [Column 25](../00025-noisy-feedback/README.md) keeps
two counts per patch for each pair. A strict majority supplies the
answer. Empty or tied entries use that direction's fallback vote.
Let m be the fewest contradictions with any of the ten Boolean functions
that use both inputs. After n observations the pair retires when m
reaches `3 + floor(n / 32)`.

**Reserve** adds one integer per pair, initially zero. Each local update
adds one if m stays constant and subtracts 16 if m rises. The balance is
clamped to [−16, 16]. A negative balance lowers priority until recovery.
The receiver still learns whenever queried. Idle receivers keep their
balance. Votes ignores its recorded balance.

Reserve favors a ready pair over any with a negative balance. It ranks a
cue first by how many directions have ready pairs, then by how many have
complete ready rules, then by Votes' usual counts of viable and complete
directions. Reverse lexical order breaks ties. The leading cue answers.
It and one rotating rival can each query four pairs in their active
direction. No rival earns extra turns. The only external signal is one
bit indicating whether the binary prediction was correct. Both active
directions learn from that report. No scene history goes to the learner.

## Gate 1 · Ordinary shortcut passed

Paired results show **Votes / Reserve**. Stable is the first completed
update after which A/B and the correct complete visible tables stay
selected, with any hidden direction empty. Unique is the first update
with only A/B still viable. Neither measure is available to the learner.

| Seed | Input 2 | Flips | Stable | Unique | Total errors | Pair messages |
|---|---|---:|---:|---:|---:|---:|
| 0 | Visible | 0 | 774 / 771 | 1112 / 1337 | 248 / 100 | 6592 / 6968 |
| 0 | Visible | 18 | 752 / 951 | 861 / 1028 | 296 / 204 | 6326 / 6642 |
| 0 | Hidden | 0 | 868 / 1003 | 868 / 1003 | 427 / 367 | 5689 / 5774 |
| 0 | Hidden | 18 | 820 / 949 | 820 / 949 | 442 / 361 | 5671 / 5754 |
| 1 | Visible | 0 | 864 / 670 | 986 / 1168 | 263 / 160 | 6523 / 6797 |
| 1 | Visible | 18 | 776 / 681 | 860 / 1129 | 294 / 173 | 6454 / 6698 |
| 1 | Hidden | 0 | 715 / 944 | 719 / 980 | 434 / 368 | 5547 / 5745 |
| 1 | Hidden | 18 | 704 / 950 | 704 / 973 | 466 / 342 | 5427 / 5753 |

Reserve made fewer errors in all eight comparisons, 2,075 against
2,870 in total. Cue switches fell from 522 to 363. Discarding the
last rival took longer every time. Both methods led with A/B when the
orders became uniform. Both made zero further errors on visible tasks
and 68 or 70 on hidden ones, depending on seed.

## Gate 2 · Perfect shortcut failed on early errors

Both methods led with E/F at the shift in every case. Warning is the
first time the deployed Reserve pair crossed below zero after the shift.
Change and A/B are the first predictions using another cue and A/B
respectively. These times and recovery are offsets from scene 1,280.
Recovery counts completed updates to stable selection. Tail errors cover
the last 512 predictions.

| Seed | Input 2 | Flips | Warning | Change | A/B | Recovery | Tail errors | Total errors |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | Visible | 0 | 4 | 5 | 5 | 142 / 4 | 39 / 3 | 69 / 15 |
| 0 | Visible | 18 | 4 | 5 | 5 | 151 / 4 | 35 / 3 | 63 / 43 |
| 0 | Hidden | 0 | 4 | 5 | 5 | 68 / 4 | 90 / 71 | 444 / 314 |
| 0 | Hidden | 18 | 4 | 5 | 5 | 57 / 4 | 85 / 71 | 430 / 334 |
| 1 | Visible | 0 | 11 | 12 | 13 | 153 / 12 | 50 / 4 | 73 / 17 |
| 1 | Visible | 18 | 4 | 5 | 5 | 139 / 4 | 38 / 2 | **61 / 155** |
| 1 | Hidden | 0 | 11 | 12 | 12 | 103 / 11 | 101 / 74 | 449 / 344 |
| 1 | Hidden | 18 | 4 | 5 | 5 | 91 / 4 | 95 / 73 | 439 / 384 |

Reserve met the 32-update deadline throughout. No visible Reserve run
switched cues during the last 64 scenes before the shift. Its first
warning always concerned E/F, F first, pair 3+4. In the clean visible
run on seed 1, C/E answered once before A/B took over. Elsewhere A/B
answered on the next scene. Tail errors fell from 280 to 152 with
clean feedback and from 253 to 149 with corruption, over 2,048
predictions per dose. Total errors fell from 2,028 to 1,606, while
switches rose from 240 to 264.

**The two learners had prepared different alternatives.** Reserve's
A/B already selected 1+2 and 3+4 whenever both were visible. Votes'
A-first choice in the four visible runs was 2+3, 1+2, 5+6 and 3+5
in table order. Both methods selected the empty direction and 3+4
in the hidden runs. These comparisons include changes in which pairs
got to learn before the shift. The hidden runs show a speed advantage
even when those A/B choices matched. The target rule itself never
changed. This tests abandoning a shortcut with a learned alternative
available. Acquisition after a reversal remains untested.

## Why the error limit mattered

On seed 1 with visible inputs and corruption, Reserve made **153**
errors before the shift against 23 for Votes. Its 36 fewer errors
afterward left **94 extra** in total. The allowance was 53.

* At scene 43 the thirteenth local observation of E/F, F first, 3+4,
  was flipped. The balance went from +12 to −4. D/F took the lead on
  scene 53.
* The pair got its next four observations on scenes 57, 85, 113 and
  169. The balance reached +1 on 170 before another flip on 171
  dropped it to −15. During scenes 53–382 Reserve made 138 errors,
  against four on the clean stream. Further flips and changed
  training opportunities prevent assigning that difference to one bit.
* At scene 1,278 a flip moved the same pair from +16 to zero. Its next
  observation on 1,284 brought a genuine contradiction, dropping the
  balance to −16. A/B answered on 1,285. The earlier flip also gave
  the warning a head start in both noisy seed 1 runs.

A short recovery time in local observations can be long in real scenes.
The first contradiction deserves separate testing on a rarely queried
receiver. Two reused seeds and a threshold chosen with 1% corruption
in mind provide limited evidence for other noise rates or schedules.

## Controls, cost and verification

Every final exhaustive test passed. Both methods retained all true
pairs and eliminated all other cues. Visible runs scored 46,080/46,080.
With a hidden input, A-first had no surviving receiver and scored
34,560/46,080, its exact 75% ceiling. B-first scored 46,080/46,080.

Each learner used 1,792 external bits per run and at most eight pair
messages per scene across 225 possible cue and pair choices. Votes and
Reserve used 48,229 and 50,131 messages at gate 1, then 52,825 and
53,130 at gate 2. Reserve recorded 3,652 and 3,657 crossings into
negative balance, respectively, including challengers, and 73 and
77 restorations. Computing ranks and local contradictions costs extra
work outside that message budget.

Run `make test run verify OUT=/tmp/column29` in a new or empty directory
on CPU with Python 3.10+. All [11 tests](../dev/test_error_reserve.py)
passed. All 16 Votes records reproduced Column 25. The
[independent recount](../dev/verify_error_reserve.py) tracked deficits
from full balance and errors per candidate function. It verified 57,344
scenes, 14,400 receivers, 204,315 messages and balances, 15,482,880
clean answers and the decisions. The [offline viewer](../dev/error_reserve.html.in)
passed checks at four widths down to 320 pixels, with 4,000 displayed
choices and balances checked against the records. The repeat produced
byte-identical artifacts. The archive passed SHA-256 checks and a fresh
recount.
