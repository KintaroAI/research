# c/00022 · When should a branch refuse a signal?

**Complete · 2026-12-27** · Source `c/00022` · [Plan](../tasks/00013-cue-branches.md) · [Model](../dev/cue_branches.py) · [Verification](../dev/verify_cue_branches.py) · [Makefile](Makefile)

**A comparison with the other seven cells rejected all four misleading pairs.**
When the shared rhythm ended, this raised accuracy on the hidden rule from 62.5%
to 75% by falling back to the most common answer. All visible rules stayed at
100%. Swapping cue order cut accuracy on the two visible rules to 37.5%.

[Try the cues and cells](/home/user/data/research/column/exp_00022/001_branches/comparison.html) · [Scores](/home/user/data/research/column/exp_00022/001_branches/summary.json) · [Every trial and prediction](/home/user/data/research/column/exp_00022/001_branches/evidence.json)

Choose **Show a partial solution** in the viewer. The selected pair passes
both checks, yet the receiver ignores one of its two inputs. Flip cell 2
to see the target change while the prediction stays fixed.

## Question and method

[Column 21](../00021-wall-credit/README.md) used one correctness bit to rank
senders. [Sorter 33](../../thalamus-sorter/00033-discount-activity/README.md)
rejected pairs that merely tracked a population rhythm. Can these two checks
work behind a cue that selects a private set of local cells?

AB requires both neighbors 2 and 5 to be on (AND). BA requires at least one
of 4 and 8 to be off (NAND). Repeat with two hidden cells supplying BA instead.
Every training scene draws a common activation probability of 1/8 or 7/8 with
equal chance. Given the rate, all eleven cells draw independently. Only nine
are available to the learners. Neither the rate nor the parent indices enter
selection.

We supplied a parser for the two nonblank markers. Each new order recruits a
fresh branch. Markers have zero to six intervening blanks and four final blanks.
The frozen test uses gaps of 9 to 32. Both branches train once, in both orders
from scratch, on seeds 0 and 1. Each seed and block position gets the same scenes
across conditions. Cell numbers here start at one. JSON addresses start at zero.

1. **Fit on 512 scenes.** All 36 pairs compete in parallel. Each sends its own
   discovery-order symbol from [Column 21](../dev/wall_credit.py) to a private
   receiver. Four symbols cover the four binary patches. After predicting, the
   receiver gets the correct output and updates majority votes per symbol, pooled
   across symbols and by the majority bit of the seven cells outside its pair.
2. **Rank on 128 new scenes.** Freeze the dictionaries and votes. The sender
   with the most correctness bits wins. Ties favor the first pair in numerical
   order. For the control, shuffle the 36 reward streams once per seed and block
   position. Retain each sender’s own learned receiver.
3. **Validate on another 128 scenes.** Count the winner’s own correct answers.
   Keep it with at least four net wins over the constant. The intervention also
   requires four wins over the forecast based on the other seven cells. Both
   checks use the same frozen forecasts. A refusal uses the fitted constant.
4. **Remove the rhythm.** Exhaust 512 visible rows crossed with all four hidden
   pairs. Test the first branch before and after teaching the second. Then swap
   only the opening while keeping the target fixed. No probe affects training.

## Results

The activity check with correctly assigned rewards passed every planned gate.
Each visible pair won alone at 128/128 on ranking and validation. It beat the
other seven cells by 10 to 22 validation wins. All first-branch answers and
private tables stayed unchanged in every condition, including failures.

| Ranking credit | Validation requirement | Visible pairs kept | Visible accuracy | Hidden pairs kept | Hidden accuracy |
|---|---|---:|---:|---:|---:|
| Correct | Constant | 12/12 | 100% | 4/4 | 62.5% |
| Correct | Both | 12/12 | 100% | 0/4 | 75% |
| Shuffled | Constant | 12/12 | 66.67% | 4/4 | 56.25% |
| Shuffled | Both | 2/12 | 75% | 0/4 | 75% |

“Visible” counts branches with observable parents. AB appears twice on identical
data for each seed and order, once in each BA condition. The 12 entries include
eight distinct fits. Hidden BA has four. The shuffled assignments selected no
complete visible pair. They give an illustration of misassigned credit, with
four distinct permutations in total.

### When a convincing pair has no direct connection

For hidden BA with correct credit, all four proposals beat the constant in
validation and lost to the activity forecast. The first listed pair won each
ranking tie. Parentheses give the high score out of 128.

| Seed | First | Rank leaders (score) | Validation wins by pair | Constant | Other seven |
|---|---|---|---:|---:|---:|
| 0 | AB | 3+5, 5+6, 5+8 (105) | 99 | 76 | 110 |
| 0 | BA | 5+7, 5+9 (106) | 104 | 87 | 112 |
| 1 | AB | 2+8, 5+9 (104) | 98 | 75 | 112 |
| 1 | BA | 1+7 (108) | 102 | 79 | 110 |

After shuffling, the respective leaders were (2+5, 4+8, 6+9), (2+9, 3+4),
(3+6, 7+8) and (6+9). No visible task had a rank tie under either assignment.
Of 2,304 fitted symbol bins across all candidates, 12 tied. They used the
pooled guess. No selected pair had a tied bin. The pooled and activity votes
never tied. A pooled tie would predict zero.

On the fair test, hidden NAND is one on three of every four hidden pairs for
**every** visible row. Predicting one always earns the maximum 1,536/2,048.
Each accepted false pair used its own NAND table. It agreed with the independent
hidden NAND with probability (3/4)² + (1/4)² = 62.5%. This accounts for the
entire improvement after refusal.

### Why a passed check still needs a test

With seed 0, BA first and shuffled rewards, AB chose 3+5. Its validation count
was 119 against 75 for the constant and 109 for activity. The learned table
copied cell 5. That rule misses precisely the fair rows with cell 5 on and
cell 2 off, giving 75%. This same AB fit accounts for both shuffled visible
acceptances. The activity test can admit a useful fragment of a rule.

With correct credit and both gates, reversing only the markers gave 768/2,048
on each visible task when both pairs were visible. With hidden BA, the reversal
gave 512/2,048 on AB and 768/2,048 on BA. Every first answer survived the
second block because the parser routed the updates into separate tables.
These checks establish the role of routing. Discovering the cue relation and
protecting shared weights remain open.

## Costs and reproduction

Per branch and credit assignment, fitting and ranking use 36 × 640 symbol
messages. Validation adds 128. That is **23,168 two-bit messages and 23,168
one-bit correctness signals**. Only the ranking returns choose the nominee.
The receiver gets clean supervision and computes a separate activity bit for
each candidate on 512 fitting scenes and the winner on 128 validation scenes,
18,560 extra bits. The controls reuse the fitting and ranking records. A deployed
branch uses one symbol or a constant. The comparison assumes access to the
other seven cells in training, fixed trial boundaries and exhaustive pair search.

Run `make test run verify OUT=/tmp/column22` here with Python 3.10+ on CPU,
using only the standard library. [Eight tests](../dev/test_cue_branches.py)
cover cue parsing, sender and receiver isolation, tie and threshold rules and
matched scenes. A separate implementation recomputed the dictionaries and
votes directly by patch, checked all 12,288 training scenes, 576 candidates,
32 validation traces and 327,680 frozen answers. The
[standalone display](../dev/cue_branches.html.in) embeds the same score data.
The archive includes `SHA256SUMS`.

Next, test whether a second candidate can improve on a partial solution when
only one of its two useful inputs has been found. Keep fresh validation data
for each new comparison to expose overfitting.
