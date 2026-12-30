# F383 · Can two reader checks do the work of four?

**Success** · [Plan](../tasks/00371-subword-finalists.md)
· [Decision rules](../dev/finalist_policy.py)
· [Study](../dev/subword_finalists.py)
· [Tests](../dev/test_subword_finalists.py)
· [CPU check](../dev/audit383.py)
· Source `83f9eee0` · `exp/00383`
· [Verified scores](/home/user/data/research/llm-fundamentals/exp_00383/001_finalists/verified.json)

**Two checks retained 93.75% of the prediction improvement
from four while using 41.92% fewer reader positions.** Two
passed the registered test, narrowly. The paired lower bound
for its advantage over the 85% retention floor was just
**0.000030 bits per new subword**. One check retained 74.46%
and missed the floor.

Across 24 more ways of splitting the earlier stories for
fitting and calibration, Two met the point criteria 21 times.
Its median retention was 88.32%. Four saved more bits on every
split. Two is a promising lower-cost option. Its small margin
over the floor needs confirmation on fresh stories.

## Same search, fewer checks

Use the same 3,840 questions as [F376](../00376-subword-width/README.md).
Each has one trial with the correct record and one without it.
A bank holds 24,576 records of 64 subwords. After a hidden
interval of 96 subwords we observe the next 96. F370's trained
model searches the bank at width 64. Keep the same ordered list
of four passages in every condition.

A **check** uses the frozen [F258](../00258-subword-dense/README.md)
reader to score those 96 observed subwords after a candidate.
When checking more than one, select the cheapest candidate.
Resolve ties in retrieval order.

* **Four** checks all four retrieved candidates. It repeats
  [F380 Price2](../00380-subword-accept/README.md) exactly. The
  earlier name refers to its two inputs for deciding whether to
  open the winner.
* **Two** checks only ranks one and two. Both Two and Four decide
  using the winner's savings over the recent prefix on the last
  64 observed subwords, **G**, and the full price difference
  between runner-up and winner, **P**.
* **One** checks only the first candidate. Since there is no
  runner-up, its second signal is the winner's savings over
  the recent prefix on just the last 32 subwords.
* **Gain1, Gain2 and Gain4** use only G and a calibrated threshold.
  The three controls isolate the effect of checking fewer
  candidates with the same refusal signal.

Accepting puts the selected older record immediately before the
96 observed subwords. Declining uses just the 96, called
**Suffix**. Measure cost over 32 new subwords with earlier true
targets visible. Each reader-only rule makes its choice without
cosine scores or any signal about whether the source is present.

## Registered comparison

With only the recent text, Suffix cost 2.44336 bits per new
subword. Two saved 0.01192 bits when the source was available
and Four saved 0.01272. The average loss from checking fewer
candidates was 0.00080 bits. The paired interval for that loss
includes zero.

The test asked how much savings Two retained. For each paired
question subtract 85% of Four's savings from Two's. The mean and
its lower 95% bound had to be positive. Separately Two needed
a point saving of at least 0.010 bits with a lower bound above
zero, missing-source cost below 0.005 including its upper bound
and at least 40% fewer logical reader positions.

| Two, bits per new subword | Estimate | Paired 95% interval |
|---|---:|---:|
| Present savings above 85% of Four | +0.001112 | +0.000030 to +0.002209 |
| Present savings vs Suffix | +0.011922 | +0.009969 to +0.013906 |
| Missing extra cost vs Suffix | +0.000807 | +0.000022 to +0.001610 |
| Present savings vs Four | −0.000795 | −0.001921 to +0.000366 |
| Missing extra cost vs Four | −0.000100 | −0.000753 to +0.000577 |

The lower bound on Two's absolute gain is just below 0.010.
The plan applied that threshold to the point estimate. Two
also caused a small measurable cost increase relative to Suffix
when the source was missing. Its upper bound stayed inside the
registered limit.

The secondary comparison, One, saved 0.00947 bits and missed the
85% floor by 0.00134 (−0.00271 to +0.00009 for savings above
the floor). It did save 62.97% of the reader positions.

Use 5,000 paired bootstrap resamples with seed 3830, keeping
banks and fitted rules fixed. The primary comparison applies to
the original F380 split. The other comparisons describe which
tasks changed and how stable the numbers were across splits.

## What the reader did with fewer candidates

Each row covers 3,840 source-present and 3,840 missing trials.
In the first group, Checked counts trials where the source was
among the records actually priced. Winner counts correct choices
before refusal. Right and Wrong count accepted records. Missing
counts openings in the opposite bank. Saved and Extra are relative
to Suffix in the present and missing trials respectively.

| Method | Checked | Winner | Right | Wrong | Present cost | Saved | Missing | Extra |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| One | 1,009 | 1,009 | 576 | 137 | 2.43389 | 0.00947 | 158 | 0.00102 |
| Two | 1,260 | 1,180 | 728 | 145 | 2.43144 | 0.01192 | 208 | 0.00081 |
| Four | 1,494 | 1,264 | 766 | 140 | 2.43064 | 0.01272 | 207 | 0.00091 |
| Gain1 | 1,009 | 1,009 | 590 | 142 | 2.43350 | 0.00986 | 161 | 0.00122 |
| Gain2 | 1,260 | 1,180 | 660 | 140 | 2.43268 | 0.01069 | 195 | 0.00060 |
| Gain4 | 1,494 | 1,264 | 605 | 118 | 2.43390 | 0.00946 | 176 | 0.00082 |

The runner-up margin mattered. Over Gain2, Two saved another
0.00124 bits (0.00016 to 0.00235). Over Gain4, Four saved another
0.00326 (0.00204 to 0.00458). For one candidate, adding savings
on the final 32 observed subwords gave no clear benefit
(−0.00039, interval −0.00096 to +0.00018). Forcing a read of
every selected record cost 2.46729, 2.45725 and 2.45265 bits
respectively, all worse than Suffix.

### Why losing 234 source candidates cost only 38 correct reads

Four checked 234 additional correct passages. Of those, 175
won the pricing comparison. The extra competition also displaced
91 correct winners from Two, leaving a net increase of 84.
After refusals, four checks gave 38 additional correct openings.

| Which method opened the correct record | Questions | Two's contribution to savings over Four |
|---|---:|---:|
| Two only | 75 | +0.001355 |
| Four only | 113 | −0.002071 |
| Both | 653 | 0 |
| Neither | 2,999 | −0.000079 |

The last column averages each group's change over all 3,840
questions. Of the 113 openings Two lost, 85 came from the third
or fourth record. Two had declined to read on 78 of those and
opened a different record on seven. On the remaining 28, both
methods picked the same winner and only Four accepted.

Of the 75 openings Two gained, 40 came from accepting a winner
that Four had declined. For 35, another passage beat the correct
winner when all four records competed. The decisions to open
and to compare more records can both affect a correct match.

Expanding after **every** refusal would check the extra passages
on 2,967 of 3,840 present questions and 3,632 of 3,840 missing
ones. The pattern suggests first testing whether useful expansions
can be recognized from the first two prices within a small budget.

## Separate training and calibration

Use [F360](../00360-subword-longrecall/README.md)'s 1,536
questions, disjoint from F376. Shuffle them with F380's seed
3801. Use 1,024 questions to fit each rule. On both the present
and missing trials predict whether the selected candidate is
the true source. Standardize by fitting means and population
standard deviations and use logistic regression with two slopes,
an intercept and a penalty of half the sum of squared slopes.
Each budget uses labels from its own winner.

On the remaining 512 questions use only the missing trials.
Set the threshold at the 26th largest score. Accept only strictly
higher scores. This allows up to 25 false openings in calibration.
The Gain controls calibrate G directly. No targets or future
costs enter either stage.

Repeat with 24 more splits, seeds 38301 through 38324. Keep
each question's two trials in the same role. The minimum
numbers of correct winners in the fitting samples were 251, 290
and 321 respectively, all above the floor of 100.

### How stable was the result?

The table gives the 10th, 50th and 90th percentiles over just
the 24 additional splits. Initial4 and Joint4 add cosine and
its margin to Four's two signals. As in F380, Initial4 uses
the initial key and Joint4 uses the trained key on the same
four candidates.

| Rule | Present savings vs Suffix | Missing extra cost vs Suffix | Missing opens, range |
|---|---|---|---:|
| One | 0.00917, 0.00979, 0.01052 | 0.00090, 0.00101, 0.00122 | 131–281 |
| Two | 0.01104, 0.01134, 0.01205 | 0.00059, 0.00067, 0.00078 | 159–273 |
| Four | 0.01249, 0.01286, 0.01345 | 0.00092, 0.00097, 0.00107 | 181–267 |
| Gain1 | 0.00942, 0.00964, 0.01028 | 0.00108, 0.00117, 0.00150 | 141–259 |
| Gain2 | 0.01019, 0.01072, 0.01154 | 0.00039, 0.00048, 0.00052 | 147–276 |
| Gain4 | 0.01049, 0.01112, 0.01200 | 0.00088, 0.00092, 0.00109 | 187–292 |
| Initial4 | 0.01330, 0.01381, 0.01411 | 0.00066, 0.00086, 0.00111 | 157–282 |
| Joint4 | 0.01290, 0.01341, 0.01384 | −0.00003, 0.00018, 0.00057 | 147–263 |

Two retained 84.57%, 88.32% and 92.69% of Four's improvement
at those three percentiles. It missed the 85% floor in three
splits. All 24 met the absolute savings and missing-source point
thresholds. One missed the relative floor on every split.
These counts test point estimates only. The splits overlap and
share the same evaluation questions.

Joint4 saved more on present trials than Four in 21 of 24
splits but beat Initial4 in only three. On missing trials,
**Joint4 cost less than both in every split**. Its median paired
advantage was 0.00080 bits over Four and 0.00065 over Initial4.
It opened fewer missing records than Four in 22 splits and fewer
than Initial4 in 23. The trained key's earlier advantage on
missing sources survived changes to calibration within this panel.
The effect on a different bank is unknown.

## Reader work

For k candidates, pricing costs k × (95 + 127 + 159) positions.
Include 63 + 95 more for the reference. The final read costs
191 positions when accepting and 127 when declining. The table
covers all 7,680 trials. Physical positions include final batches
padded to multiples of 32. Reduction uses logical positions.

| Checks | Positions before final | Opens | Logical total | Physical total | Reduction |
|---|---:|---:|---:|---:|---:|
| One | 539 | 871 | 5,170,624 | 5,176,288 | 62.97% |
| Two | 920 | 1,081 | 8,110,144 | 8,114,656 | 41.92% |
| Four | 1,682 | 1,113 | 13,964,352 | 13,968,864 | — |

The original [F376 lookup](../00376-subword-width/README.md#what-did-the-extra-search-cost)
is unchanged. Every rule needs 1,022 branch scores and 192 leaf
scores per question. We reused the retrieved addresses. F376
measured 0.016 seconds of query encoding and 3.058 seconds of
tree search for these trials. The tree needs 10,583,552 index
bytes per bank plus the original text and shared models.

### Elapsed time after retrieval

For each main budget we actually ran only its allowed candidate
checks and a conditional final read for every trial. Times below
are batched seconds. Decide includes computing both signals and
applying the fitted rule. Totals also include fetching and
packing. The RTX 4090 ran concurrent work.

| Checks | Price | Reference | Decide | Final | Total |
|---|---:|---:|---:|---:|---:|
| One | 3.336 | 2.219 | 0.004 | 1.114 | 6.674 |
| Two | 6.712 | 2.209 | 0.006 | 1.121 | 10.050 |
| Four | 13.338 | 2.212 | 0.008 | 1.124 | 16.687 |

Two used 39.78% less elapsed time than Four after retrieval in
this run. The position threshold was independent of elapsed time.

Outside the totals, the same checks and reference on the fitting
panel took 2.41, 3.53 and 6.24 seconds. Fitting and calibrating
all 25 splits took 0.457 seconds. Scoring the fixed features
across rules and splits took 0.008 seconds. Reading each selected
record without refusal for evaluation took 1.11–1.14 seconds
per budget. The Gain and split comparisons reused these costs
and Suffix. Calculating the summaries took 2.35 seconds. Setup
took 10.30 seconds and the main run took 61.75.

## Qualification and reproduction

The two earlier pilot panels confirmed that supplying the correct
older passage or all preceding text saved at least 0.02 bits per
new subword. Checks covered frozen model identities, document
separation, shuffles, known prices and winners, ties, refusal
boundaries, altered rows and unchanged first predictions when later
targets changed. The reader reproduced the archived prices of all
checked candidates. Changing costs for unchecked candidates left
decisions unchanged. Four repeated F380's Price2 parameters,
scores and choices exactly.

All 49 tests passed. Replaying the three reading budgets matched
every prediction cost. An independent CPU audit checked all
25 assignments, the fitted model optima, thresholds, source
identities, choices, positions and paired outcomes. F376 is a
previously studied open panel. We kept shard 48 and the closed
exam unused. The next direct check would freeze these decisions
and repeat Two versus Four on fresh stories.

From here use the [Makefile](Makefile) with `DATA` pointing to
the archived fundamentals studies through F380, `CACHE` to the
F257 cache and the original 4090 in PCI bus order.

```sh
export OUT=$(mktemp -d) CUDA_VISIBLE_DEVICES=1
make test preflight
```

Read the [gates](../tasks/00371-subword-finalists.json) and
check `$OUT/setup.json` before continuing.

```sh
make run verify
cmp "$OUT/scores.json" "$OUT/verified.json"
```

Verification includes the CPU audit. For the archived
[tables](/home/user/data/research/llm-fundamentals/exp_00383/recount.log)
and [changes in selection](/home/user/data/research/llm-fundamentals/exp_00383/change-command.log),
export `t` pointing to the directory containing `001_finalists`,
`data` pointing to the fundamentals archive and `py` to the
study interpreter. Run `bash "$t/recount.log"` and
`bash "$t/change-command.log"`.
