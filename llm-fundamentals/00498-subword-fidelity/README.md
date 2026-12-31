# F498 · Replay identified the closest imitation, while Recent predicted better

**Imitation passed. Prediction missed. Their difference passed.**
[Plan](../tasks/00486-subword-fidelity.md) · [Checks](../tasks/00486-subword-fidelity.json)
· [Results](/home/user/data/research/llm-fundamentals/exp_00498/001_fidelity/verified.json)
· [Runner](../dev/subword_fidelity.py) · [Prices](../dev/fidelity_prices.py)
· [Rankings](../dev/fidelity_scores.py) · [Tests](../dev/test_subword_fidelity.py)
· [CPU audit](../dev/audit498.py) · Source `9e5df241` · `exp/00498`

**One captured row ranked all ten pairs correctly by how closely
the replacements reproduced the dense model's probabilities.**
The same ordering got seven pairs right for predicting actual
words and missed the winner. The difference was three pairs
[3, 3] in paired 95% intervals over 64 fresh report windows.

Time8 stayed closest to the original dense model. **Recent**
had the lowest actual loss among replacements, saving .001809
[.001411, .002223] bits per subword against Time8. Full still
beat all five in overall predictive cost. All five met the
registered practical margins on this larger panel.

For a quick check of imitation, the archived head outputs worked
well here. For selecting a replacement on prediction quality,
running 16 separate validation windows per method and using
actual loss predicted all ten pairwise comparisons correctly.
This second result is exploratory.

## Three ways to rank five replacements

1. **Head** needs the [F496](../00496-subword-replay/README.md)
   archive and NumPy. Freeze its ranking by relative output
   error across 1,024 individual attention queries from one
   validation row. Each head gets its original inputs.
2. **Validation KL** runs the frozen reader with each replacement
   in all four layers. Rank on 16 other validation rows by
   the KL divergence from the dense reader's full next-ID
   distribution. A lower KL means the reader better imitates
   the probabilities assigned to all possible answers.
3. **Validation loss** uses those same forward passes but ranks
   by the negative log probability of what actually came next.

Local uses only the causal part of the current 128-ID block and
the preceding block. Recent adds the last four earlier 32-ID
blocks plus means for skipped groups. Mean and Tree choose blocks
by query agreement. Mean drops the other groups. Tree retains
one weighted mean per skipped group. Time8 uses eight finer
means per skipped group. These use F496's binary tree over
rotated keys. They leave [F435](../00435-recsa-length/README.md)'s
DenseLong parameters fixed.

Use zero-based [F257](../00257-subword-corpus/README.md) validation
rows 2–17 and report rows 17–80. Leave a full gap row on each
stream after the corresponding F496 data. Each 4,096-ID row
starts with fresh attention state. Predict the next actual ID
at every position. Fix both validation rankings before scoring
the 64 report rows. Repeat the analysis on the last 1,024
positions with that slice's validation rankings. Keep Head fixed.
These are separate rows in familiar open streams.

## Which order transferred?

From closest to farthest, Head and validation KL both ranked
**Time8, Tree, Recent, Mean, Local**. The report KL and number
of changed first choices agreed on both the full window and
the tail. Validation loss ordered **Recent, Tree, Time8, Mean,
Local** over full windows, matching the report exactly.
Those first three reversed all three of their mutual comparisons
relative to Head.

On the tail, validation loss ranked **Mean, Recent, Tree, Time8,
Local**. Report loss exchanged the last two. The mean difference
between the two leaders was uncertain. Time8 had the largest
measured tail loss among the alternatives.

Each entry counts strict matches out of ten pairs [95% interval].
The last column subtracts the loss match count from the KL match
count within each resample. Bold entries in the three target
columns passed. Validation KL and Head give identical orders
and results here.

| Positions and ranking | Report KL | Report loss | Changed top choices | Extra KL matches |
|---|---:|---:|---:|---:|
| All, Head | **10 [10, 10]** | 7 [7, 7] | **10 [10, 10]** | 3 [3, 3] |
| All, validation KL | **10 [10, 10]** | 7 [7, 7] | **10 [10, 10]** | 3 [3, 3] |
| All, validation loss | 7 [7, 7] | **10 [10, 10]** | 7 [7, 7] | −3 [−3, −3] |
| Tail, Head | **10 [10, 10]** | 3 [1, 5] | **10 [10, 10]** | 7 [5, 9] |
| Tail, validation KL | **10 [10, 10]** | 3 [1, 5] | **10 [10, 10]** | 7 [5, 9] |
| Tail, validation loss | 4 [4, 4] | **9 [7, 10]** | 4 [4, 4] | −5 [−6, −3] |

Passing required the same best alternative, at least eight
correct pairs and a paired lower bound above five. Ties on
report earn no credit. Resample whole report rows 5,000 times
with seed 4981, keeping every method and target paired.
The intervals condition on frozen rankings. They do not
measure uncertainty in which validation rows were sampled.

## Probability and first-choice results

KL and loss are in bits per subword. Error and changed first
choices use report targets. Gained counts cases where the
alternative corrected Full's wrong choice. Lost counts the
opposite. Changes between two wrong choices count only in
Changed.

### All 262,144 report targets

| Reader | Val. KL | Report KL | Val. loss | Report loss | Error | Changed | Gained | Lost |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full | .000000 | .000000 | 2.070101 | 2.052501 | 35.617% | 0 (0.00%) | 0 | 0 |
| Local | .048014 | .046698 | 2.091693 | 2.070264 | 35.773% | 18,952 (7.23%) | 5,033 | 5,443 |
| Recent | .013741 | .013452 | 2.073652 | 2.055134 | 35.651% | 10,067 (3.84%) | 2,765 | 2,853 |
| Mean | .028706 | .027563 | 2.077369 | 2.058764 | 35.629% | 14,340 (5.47%) | 3,976 | 4,007 |
| Tree | .012626 | .012300 | 2.074423 | 2.055892 | 35.674% | 9,526 (3.63%) | 2,594 | 2,743 |
| Time8 | .011698 | .011383 | 2.075993 | 2.056943 | 35.671% | 9,054 (3.45%) | 2,472 | 2,613 |

Mean changed more predictions than Time8 overall, but gained
3,976 correct first choices and lost 4,007. Its net deficit
was only 31, compared with 141 for Time8. Recent minimized
the probability cost among alternatives. Mean made the fewest
first-choice errors among them.

### Last 1,024 positions per row, 65,536 targets

| Reader | Val. KL | Report KL | Val. loss | Report loss | Error | Changed | Gained | Lost |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full | .000000 | .000000 | 2.098340 | 2.043991 | 35.762% | 0 (0.00%) | 0 | 0 |
| Local | .083401 | .080456 | 2.111017 | 2.050622 | 35.727% | 6,790 (10.36%) | 1,896 | 1,873 |
| Recent | .029225 | .028001 | 2.101374 | 2.046452 | 35.825% | 4,169 (6.36%) | 1,155 | 1,196 |
| Mean | .061547 | .058507 | 2.100834 | 2.045221 | 35.625% | 5,868 (8.95%) | 1,672 | 1,582 |
| Tree | .027409 | .026285 | 2.103469 | 2.048990 | 35.899% | 4,061 (6.20%) | 1,108 | 1,198 |
| Time8 | .026039 | .025020 | 2.108385 | 2.052778 | 35.904% | 4,000 (6.10%) | 1,084 | 1,177 |

## Practical limits versus Full

We required upper paired 95% endpoints below .02 extra bits
and .5 percentage points of extra first-choice error. Every
row cleared both limits in both slices. Local's overall
upper cost approached the limit at .019719. F496 on different
rows was inconclusive for Local. Passing these tolerances is
compatible with a measurable increase in loss.

| Reader | Extra bits | Error upper, pp | Tail extra bits | Tail error upper, pp |
| --- | ---: | ---: | ---: | ---: |
| Local | .017764 [.015782, .019719] | .2251 | .006631 [.001522, .011661] | .1511 |
| Recent | .002633 [.001746, .003470] | .0832 | .002461 [−.000032, .004951] | .1999 |
| Mean | .006264 [.004754, .007756] | .0679 | .001231 [−.003056, .005611] | .0290 |
| Tree | .003391 [.002481, .004305] | .1034 | .005000 [.002465, .007617] | .2655 |
| Time8 | .004443 [.003557, .005336] | .1068 | .008787 [.006278, .011479] | .2701 |

## All paired prediction differences

Positive values mean the first reader spent more bits on the
actual next subword. Brackets give paired 95% intervals.
These exploratory contrasts share the same rows and methods.

| Mean loss difference | All positions | Last 1,024 |
| --- | ---: | ---: |
| Local minus Recent | .015130 [.013444, .016812] | .004170 [−.000213, .008460] |
| Local minus Mean | .011500 [.010250, .012764] | .005401 [.002881, .007935] |
| Local minus Tree | .014372 [.012635, .016099] | .001632 [−.002565, .005791] |
| Local minus Time8 | .013321 [.011545, .015075] | −.002156 [−.006694, .002215] |
| Recent minus Mean | −.003630 [−.004891, −.002348] | .001231 [−.002783, .005181] |
| Recent minus Tree | −.000758 [−.001174, −.000356] | −.002538 [−.003766, −.001450] |
| Recent minus Time8 | −.001809 [−.002223, −.001411] | −.006326 [−.007662, −.005108] |
| Mean minus Tree | .002872 [.001653, .004064] | −.003769 [−.007446, −.000175] |
| Mean minus Time8 | .001821 [.000513, .003102] | −.007557 [−.011438, −.003692] |
| Tree minus Time8 | −.001051 [−.001229, −.000873] | −.003788 [−.004281, −.003316] |

## Work and verification

Head reuses a single capture without model calls. The two
validation rankings share 96 forward passes, including Full.
This costs 393,216 positions across six policies for 65,536
targets. The report uses 384 passes and 1,572,864 positions
for 262,144 targets. In each pass all four layers run for
every position. Each position produces 10,000 logits. Together
this is 31,457,280 attention head queries, 19,660,800,000 logits
and 1,638,400 comparisons of full distributions. Fresh verification
repeats both splits. There is no training or speed comparison.

We used the same RTX 3090 as F496 with TF32 disabled, FP32
for the model and FP64 for the final log probabilities, target
losses and KL. The KL direction is Full to candidate. It weights
each log probability ratio by Full's probability. Report values
in bits. The old FP32 loss path also ran at every position.

All six sets of 4,096 historical first-row losses and first
choices matched exactly. We checked native Dense, changed
the suffix from position 3,053 onward, and recovered identical
earlier logits for every method. An independent CPU normalization
differed by at most 1.73e−15 bits in the KL controls. Tests
covered an inaccurate teacher, tied choices and methods,
a bound-only miss, and contrasting full versus tail rankings.

Use the [Makefile](Makefile), F257, F435, F496 and a fresh OUT
on GPU 0 in PCI order. Run `make test preflight`, inspect the
controls and admit, then `make run verify`. We saved all targets,
choices, losses and KL plus the full logits at positions 0, 255,
2,047, 3,072 and 4,095 per row in the
[archive](/home/user/data/research/llm-fundamentals/exp_00498/001_fidelity/).

All arrays matched in a fresh process with reversed execution
order. The CPU audit independently checked full distributions
at the five sampled positions per row, all labels, archived
losses, rankings, work counts and paired decisions. The largest
absolute gap between FP32 and FP64 loss calculations was under
.00000236 bits. Minimum measured KL was −9.09e−16 bits from
rounding. Both development suites passed.

These five related methods and this one 4K checkpoint give a
narrow test. This result does not establish whether the same
ranking transfers to rare details, generated stories or new
models. A direct test on matched long-range recall questions
would separate preservation of a particular fact from average
agreement with the dense reader.
