# c/00032 · Which neighboring inputs deserve a connection?

**Complete · 2026-12-27** · Source `c/00032` · [Plan](../tasks/00023-learned-neighbors.md) · [Model](../dev/learned_neighbors.py) · [Reproduce](Makefile)

**Learning which six senders to keep helped when copies diverged.** With
two pair checks per receiver, the adjusted shortlist made **130 errors
in 8,192 visible predictions** after the break. Fixed links made 1,796,
shuffled links 2,165 and unrestricted competition 1,867. Every one of
Adjusted's predictions used a strict pair vote. No fallback contributed.

**The full claim missed its gate.** Giving unrestricted competition extra
early checks (Wide) produced three ties on the final fair test. Wide also
made fewer mistakes over the full stream. Ordinary association (Raw)
matched every final fair score. Discounting the rhythm removed decoys,
but its extra predictive value remains unproven.

[Inspect the senders and predictions](/home/user/data/research/column/exp_00032/001_connections/comparison.html) · [Scores](/home/user/data/research/column/exp_00032/001_connections/summary.json) · [All observations and votes](/home/user/data/research/column/exp_00032/001_connections/evidence.json) · [CPU seconds](/home/user/data/research/column/exp_00032/001_connections/cpu.json)

## A shortcut breaks

In the viewer choose **3201 · visible · clean**, receiver **2**, Adjusted.
Senders 4 and 17 supply the two inputs to AND. Senders 3 and 19 copy
them perfectly for 384 scenes. The receiver has learned the correct
operation on those copies. Starting at 385 the copies draw their own
bits. The receiver still gets the first 15 answers right. At 400 both
copies turn on while sender 4 is off. At 401 both originals are on while
sender 3 is off. After five consecutive errors across three choices of
pair, the receiver selects 4 and 17 at 405 and stays there.

The wiring decision happened only once, after scene 128. It preserved
both sets of inputs. All changes after that came from local competition.

## Protocol

Eight receivers each predict AND of two consecutive senders on a ring
of eight. Eight copies and eight decoys bring the total to 24. The learner
gets shuffled IDs. Every 16 scenes, rates alternate between 1/4 and 3/4
for originals and between 1/32 and 31/32 for decoys. The copies separate
after 384 scenes, with the original rates and rhythm unchanged. Stop at
640. In the hidden control the outputs use an inaccessible independent
ring with the same rhythm. A receiver sees one correctness bit immediately
after predicting. Recover the reported target from that and the guess.
Use clean reports or flip six reports per receiver. Evaluate against clean
answers. No feedback identifies the switch, source types or corruptions.

All 276 candidate pairs start with empty tables. Each observation trains
the current leader and the least observed rival. [Reserve](../00031-repeated-patches/README.md)
keeps lifetime ballots per binary patch. Let m be the fewest disagreements
with a Boolean function depending on both inputs. When m rises, subtract
16 from the pair's balance. Otherwise add one. Clamp to ±16.
For this test, demote pairs with m ≥ 3 + floor(observations / 32)
instead of deleting them. Recheck after every local update. Among pairs
of equal demotion status prefer nonnegative balances, more entries with
a majority, more observations, then lower sender IDs. The leader's patch
majority predicts, with zero on a tie or empty entry.

After the first 128 scenes, change which pairs compete. Keep the votes
on surviving pairs. Each restricted list of six permits 15 pairs.

| Arm | Connections |
|---|---|
| Adjusted | Rank the 24 senders separately per receiver by association within low and high activity. Keep the top six. |
| Raw | Score the same sender and reported target without separating activity levels. |
| Fixed | Six random senders chosen before seeing the stream. |
| Shuffled | Permute Adjusted lists between receivers without fixed points. All sender and receiver degrees are preserved. |
| Open | Continue competing over all 276 pairs. |
| Wide | Keep all pairs and check 28 per step for the first 128 scenes. Then check two. |

Adjusted borrows the population comparison from [S33](../../thalamus-sorter/00033-discount-activity/README.md).
For each sender, mark high when at least 12 of the other 23 senders
are on. In each group count sender and reported target combinations.
Sum n times absolute covariance across the groups, equivalent per group
to `abs(n00*n11 - n01*n10) / n` with zero for an empty group. Raw pools
both groups first. Lower IDs win ties. This is a supervised single-input
ranking. S33 assessed a finished pair against the background.

## Visible results

Errors over 2,048 live forecasts per condition after copies separate.
The last columns count errors on **new, independent fair inputs** with
the copies still separate. Freeze the leader and its table after scene
640. All methods and both noise conditions see identical draws per seed.

| Seed | Flips | Adjusted | Raw | Fixed | Shuffled | Open | Wide | Fair Adjusted | Fair Raw | Fair Wide |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 3201 | 0 | 24 | 33 | 423 | 523 | 446 | 53 | 0 | 0 | 0 |
| 3201 | 6 | 42 | 42 | 455 | 581 | 446 | 126 | 66 | 66 | 174 |
| 3202 | 0 | 26 | 27 | 453 | 545 | 472 | 72 | 0 | 0 | 0 |
| 3202 | 6 | 38 | 34 | 465 | 516 | 503 | 117 | 0 | 0 | 0 |

The [decision rule](../tasks/00023-learned-neighbors.md#decision-and-stopping-rule)
requires fewer mistakes on every stream, the common subset where both
have strict votes, and every final fair test. Adjusted passed all three
against Fixed, Shuffled and Open. Against Wide it passed both live checks
but tied on three fair tests. Against Raw it tied once and lost once live,
then tied on all four fair tests. A tie fails the strict gate even at zero.

| Control | Both strict | Adjusted errors there | Control errors there | Control errors on fair test |
|---|---:|---:|---:|---:|
| Raw | 8,192 | 130 | 136 | 66 |
| Fixed | 8,187 | 129 | 1,793 | 2,384 |
| Shuffled | 8,189 | 129 | 2,165 | 2,430 |
| Open | 6,986 | 108 | 1,405 | 1,724 |
| Wide | 8,182 | 130 | 365 | 174 |

**What was retained?** In the four conditions, both Adjusted and Raw
kept the true pair in 32/32 lists. Fixed and Shuffled each kept it in
2/32. Counting selected senders across these lists, Adjusted retained
only **1/192** decoys against Raw's **64/192**. Eliminating decoys changed
the last places in lists that already had room for both originals and
their copies. It did little for the final answers.

Adjusted entered the break using an AND with at least one copied input
on 23/32 receivers. It finished with 31/32 correct original AND tables.
On clean feedback all 11 copy users settled in 7–56 updates. With flips
11 of 12 settled in 7–230. The remaining receiver, number 3 on 3201,
ended on the wrong pair. Recovery counts updates until selection stays
correct through the end. The two noise doses reuse the same examples.

### Break the shortcut independently of the rhythm

Probe errors on 8,192 visible predictions per column. Each cell gives
the frozen score **before → after** the 256 updates on diverging copies.
Use the same fresh random draws under all four interventions. Aligned
rhythm tests the original distribution without any return practice.

| Arm | Aligned rhythm | Aligned fair | Broken rhythm | Broken fair |
|---|---:|---:|---:|---:|
| Adjusted | 0 → 0 | 0 → 0 | 1,432 → 45 | 1,823 → 66 |
| Raw | 0 → 0 | 0 → 0 | 1,652 → 45 | 2,012 → 66 |
| Fixed | 1,551 → 1,567 | 1,966 → 2,045 | 1,888 → 1,920 | 2,332 → 2,384 |
| Shuffled | 1,920 → 1,920 | 2,318 → 2,219 | 2,698 → 2,113 | 3,247 → 2,430 |
| Open | 892 → 1,474 | 900 → 1,741 | 2,047 → 1,429 | 2,286 → 1,724 |
| Wide | 0 → 129 | 0 → 139 | 1,424 → 146 | 1,773 → 174 |

Changing the rhythm alone caused no error for Adjusted while the copies
still agreed. Separating copies hurt even with the original rhythm.
Returning to identical copies can mask the remaining wrong choice.

## Costs and the competing result

Live errors on all visible receivers. The first 128 steps cover 4,096
predictions, each subsequent stage 8,192 and the full stream 20,480.
Calls count two-bit pair messages for eight receivers over one 640-step
condition. CPU seconds cover all eight conditions of that arm including
hidden inputs, candidate ranking and logging, excluding probes and I/O.

| Arm | First 128 | Next 256 | Last 256 | Lifetime | Pair calls | CPU seconds |
|---|---:|---:|---:|---:|---:|---:|
| Adjusted | 1,017 | 80 | 130 | 1,227 | 10,240 | 3.12 |
| Raw | 1,017 | 77 | 136 | 1,230 | 10,240 | 2.81 |
| Fixed | 1,017 | 1,674 | 1,796 | 4,487 | 10,240 | 3.13 |
| Shuffled | 1,017 | 1,949 | 2,165 | 5,131 | 10,240 | 3.06 |
| Open | 1,017 | 1,429 | 1,867 | 4,313 | 10,240 | 4.57 |
| Wide | 581 | 13 | 368 | 962 | 36,864 | 9.67 |

Every method except Wide counts activity on 128 scenes and updates
24 sender statistics per receiver per scene (24,576 updates per
condition). They compute both scores, including those ignored by a
control. Adjusted and Shuffled do the same six-way selection from those
scores. Only their assignment differs. Fixed has preassigned lists.
Open ignores both scores and sorts a wider set of local competitors.

Wide replaces that first-stage work with one extra full pair check per
sender update plus two per receiver per scene for counting, final scores
and sorting. The resulting 26,624 extra pair votes deliberately favor
Wide. This is a common budget in counted work slots. A complete Reserve
update is much costlier than incrementing one count. Wide used 3.6 times
as many pair calls and about 3.1 times as much CPU as Adjusted. We have
no exact runtime-matched comparison to unrestricted competition.

**Wide won on lifetime mistakes in all four visible cases.** Its head
start outweighed the slower recovery. The shortlist helps after the
break and under sparse competition. The experiment gives no basis for
preferring it when wide early exploration is affordable and acquisition
counts equally.

## Hidden inputs and refusal

Every method always predicts. Separately, flag a refusal if the leader
is demoted or its current patch lacks a strict majority. Count the
mistakes a hypothetical substitution of the receiver's historical majority
would save and introduce. The table covers 8,192 post-break answers per
visibility condition. The majority alone missed 2,512 visible and 2,594
hidden. Each flag on a visible case declines an answer with the required
information present in the original population.

| Arm | Visible flags | Visible saved / lost | Hidden errors | Hidden flags | Hidden saved / lost |
|---|---:|---:|---:|---:|---:|
| Adjusted | 0 | 0 / 0 | 2,525 | 8,192 | 896 / 965 |
| Raw | 0 | 0 / 0 | 2,132 | 8,155 | 1,615 / 2,079 |
| Fixed | 7,344 | 805 / 1,356 | 2,314 | 8,174 | 1,178 / 1,457 |
| Shuffled | 7,638 | 954 / 1,144 | 2,473 | 8,192 | 984 / 1,105 |
| Open | 1,206 | 0 / 0 | 2,546 | 1,504 | 0 / 0 |
| Wide | 10 | 0 / 0 | 2,354 | 3,811 | 577 / 682 |

With hidden parents, Raw kept rhythm decoys on all 192 links. That
rhythm predicts the probability of the answer. Removing it from the
final frozen test raised Raw's hidden errors from 2,109 to 2,975,
against Adjusted's 2,501 to 2,904 with copies separate. A common cause
can remain useful when the actual inputs are missing.

## Limits and reproduction

Two seeds, a single supervised wiring decision and a fixed AND rule.
The number of senders to retain and the decision time are supplied.
The score can miss relationships with no individual association.
The learner received no switch indication, yet the experiment supplied
enough places for the true senders and their duplicates. Testing
competitors with a tighter limit would expose the risk of discarding
the originals. The closed exam was untouched.

With Python 3.12 on CPU, run `make test verify` here to check the archive.
To reproduce in a fresh directory run `make run verify OUT=/tmp/c32-copy`.
The [nine tests](../dev/test_learned_neighbors.py) passed.
The [standalone recount](../dev/check_learned_neighbors.py) regenerated
the inputs, recalculated the scores and reconstructed the ballots using
explicit losses per function. It verified 704,512 pair messages, 245,760
live forecasts, 786,432 probe answers and all five decisions. A repeat
matched summary, evidence and viewer byte for byte. CPU timings vary.
The viewer passed browser checks on all eight conditions and six
methods at five widths from 320 to 1,280 pixels.
