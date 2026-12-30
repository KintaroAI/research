# F432 · When should a search check the passage before each match?

**The confidence switch missed. The fixed predecessor check passed.**
[Plan](../tasks/00420-subword-neighbor.md)
· [Gates](../tasks/00420-subword-neighbor.json)
· [Panel](../dev/timecheck_panel.py)
· [Search](../dev/timecheck_index.py)
· [Study](../dev/subword_neighbor.py)
· [Scoring](../dev/timecheck_probe.py)
· [Tests](../dev/test_subword_neighbor.py)
· [CPU audit](../dev/audit432.py)
· Source `2b6085b5` · `exp/00432`
· [Verified scores](/home/user/data/research/llm-fundamentals/exp_00432/001_neighbor/verified.json)

**Checking the predecessor on every query worked best on this
panel.** It brought 204 additional correct records to the reader,
net, across 7,680 source-present trials. Forecasts improved by
.002055 bits per new subword over searching twice as many anchors,
with the same comparison and reading budgets. It costs another
6 MiB per bank. Switching on uncertainty beat wider search, but
trailed checking every predecessor. Its advantage over random
switching remains uncertain.

## A choice at the final 96 comparisons

[F421](../00421-subword-timeread/README.md) showed that reading
earlier passages behind a match helped with names. Here every
reader gets the same amount of earlier text. We tested whether
its content also helps **choose which record to read**.

Use the same 3,840 open TinyStories questions and two independently
shuffled banks as [F386](../00386-subword-confirm/README.md). Each
bank holds 24,576 genuine 128-subword passages. Only one bank
contains a given question's source. We extended the distractors
within their original documents so a good temporal neighbor is
possible for any record. Replay every question at gaps of 0 and
32 subwords between its source and the visible 96. Predict the
next 32 with the same frozen F258 reader, revealing earlier
answers after each prediction.

Call each record's final 64 subwords its anchor. Use F370's
frozen Random keys and the batched [F426](../00426-subword-indexbatch/README.md)
tree on those anchors. Search 1,022 child summaries and the 96
anchors in the 32 best leaf groups. Now spend the last 96 scores.

* **Wide** examines the 96 anchors from the next 32 groups.
  Rank all 192 by cosine with the visible query.
* **Back** compares the same query with the 64 subwords before
  each of the first 96 anchors. Rank those 96 records by the sum
  of both cosines.
* **Adaptive** uses Back if the best two anchor scores differ
  by less than 0.0300044. This is one median
  across 15,360 separate [F376](../00376-subword-width/README.md)
  search trials, set without labels or future text. Use Wide
  otherwise. The switch chose Back on 3,462 present and
  4,073 missing trials.
* **Broken** applies the same switch but uses predecessor keys
  shifted by one slot in the shuffled bank. All actual passages
  remain intact for prediction.
* **Random** reports expected savings under uniformly reassigning
  the same number of Back decisions within each bank and gap.
  It gives an analytic control for allocation rate.

In all arms the two finalists' anchors compete on the cost of
predicting the visible query. F386's original rule sets the
winner's starting weight to 75% on acceptance and 6.25% otherwise.
Use the full 128-ID record and the query in one view, just the
query in the other. Update the weights after each true answer
as in [F395](../00395-subword-streammix/README.md).
No decision sees a source location, timing label or future word.

## Results

Each support condition has 7,680 trials, two per story. Finalist
and winner count the true record with the source present. Accepted
counts the other bank with the source missing. The last two columns
give bits saved per new subword against the recent view alone.

| Method | Finalist | Winner | Accepted when missing | Present | Missing |
|---|---:|---:|---:|---:|---:|
| Wide | 2,621 | 2,565 | 379 | +0.029514 | +0.002296 |
| Back | 2,847 | 2,769 | 373 | +0.031568 | +0.002580 |
| Adaptive | 2,784 | 2,716 | 396 | +0.031054 | +0.002338 |
| Broken | 2,214 | 2,167 | 332 | +0.024266 | +0.001875 |
| Random | – | – | – | +0.030527 | +0.002436 |

Recent cost 2.415509 bits per new subword. Giving the
same reader the true earlier 128 IDs directly reduced that cost
to 2.303814. Selecting the better forecast of Wide and
Back after seeing each full continuation could save
0.039471 with the source and 0.005856 without
it. That is an upper reference for this choice, with no means to
know it in advance.

| Contrast | Present difference [95% interval] | Missing difference [95% interval] |
|---|---:|---:|
| Adaptive − Wide | +0.001541 [+0.000585, +0.002497] | +0.000043 [-0.000322, +0.000405] |
| Adaptive − Back | -0.000514 [-0.001428, +0.000390] | -0.000242 [-0.000658, +0.000165] |
| Adaptive − Random | +0.000528 [-0.000146, +0.001180] | -0.000097 [-0.000367, +0.000173] |
| Adaptive − Broken | +0.006789 [+0.005631, +0.007980] | +0.000463 [+0.000032, +0.000895] |
| Adaptive − Recent | +0.031054 [+0.028816, +0.033381] | +0.002338 [+0.001704, +0.002983] |
| Back − Wide | +0.002055 [+0.000726, +0.003378] | +0.000285 [-0.000264, +0.000842] |
| Back − Recent | +0.031568 [+0.029282, +0.033883] | +0.002580 [+0.001927, +0.003252] |

Resample the 3,840 stories together with both interruptions,
banks and methods, 5,000 draws with seed 4321. Hold the fitted
threshold, banks and Random rates fixed. Both tests required at
least .001 extra bits saved over Wide and positive savings over
Recent, with positive lower bounds. Adaptive also had to beat
Back, Broken and Random with positive lower bounds. Each method
needed a missing-source lower bound above −.001 against Wide and
Recent. Missing-source gains can arise from unrelated passages.

**The margin identified where the check helped more.** On
low-margin source-present trials the improvement over Wide was
.003418 bits. On high-margin trials Back still led by .000936.
The point estimates favor Back in all four combinations of gap
and margin. These are descriptive subgroups. The switch needs
a way to find cases where the *direction* of that advantage
reverses. Back recovered about 28% of the gain from supplying
the right 128 subwords directly.

Back and Adaptive both passed the missing-source guards. The
small positive gains on those trials show why savings alone
cannot establish source recovery. Compare the record counts and
the Broken control as well.

## Where the strategies differed

Changes from Wide with the source present. Better and worse count
prediction changes, independently of retrieving the right story.

| Method | Added finalist | Lost finalist | Added winner | Lost winner | Better | Worse |
|---|---:|---:|---:|---:|---:|---:|
| Adaptive | 330 | 167 | 325 | 174 | 1,231 | 1,089 |
| Back | 617 | 391 | 610 | 406 | 2,137 | 2,026 |
| Broken | 80 | 487 | 80 | 478 | 1,260 | 1,613 |

Bits saved per new subword by gap and margin. Low indicates
Adaptive chose Back. High indicates it chose Wide.

| Bank | Gap and margin | Cases | Wide | Back | Adaptive | Broken | Random |
|---|---|---:|---:|---:|---:|---:|---:|
| Present | 0-all | 3,840 | +0.031394 | +0.034305 | +0.033403 | +0.025189 | +0.032811 |
| Present | 32-all | 3,840 | +0.027634 | +0.028831 | +0.028706 | +0.023343 | +0.028242 |
| Present | all-low | 3,462 | +0.019386 | +0.022804 | +0.022804 | +0.007744 | +0.021063 |
| Present | all-high | 4,218 | +0.037826 | +0.038762 | +0.037826 | +0.037826 | +0.038294 |
| Present | 0-low | 1,729 | +0.021215 | +0.025677 | +0.025677 | +0.007435 | +0.023387 |
| Present | 0-high | 2,111 | +0.039730 | +0.041373 | +0.039730 | +0.039730 | +0.040530 |
| Present | 32-low | 1,733 | +0.017560 | +0.019937 | +0.019937 | +0.008053 | +0.018745 |
| Present | 32-high | 2,107 | +0.035919 | +0.036147 | +0.035919 | +0.035919 | +0.036054 |
| Missing | 0-all | 3,840 | +0.001940 | +0.002461 | +0.001853 | +0.001692 | +0.002194 |
| Missing | 32-all | 3,840 | +0.002651 | +0.002699 | +0.002824 | +0.002058 | +0.002678 |
| Missing | all-low | 4,073 | +0.002225 | +0.002305 | +0.002305 | +0.001432 | +0.002267 |
| Missing | all-high | 3,607 | +0.002376 | +0.002891 | +0.002376 | +0.002376 | +0.002627 |
| Missing | 0-low | 2,010 | +0.001829 | +0.001662 | +0.001662 | +0.001355 | +0.001748 |
| Missing | 0-high | 1,830 | +0.002062 | +0.003339 | +0.002062 | +0.002062 | +0.002684 |
| Missing | 32-low | 2,063 | +0.002610 | +0.002932 | +0.002932 | +0.001506 | +0.002773 |
| Missing | 32-high | 1,777 | +0.002698 | +0.002429 | +0.002698 | +0.002698 | +0.002567 |

## Cost and limits

Each search scores 1,214 vectors. Each prediction uses 920
reader positions for prices and references plus 255 and 127 for
the views, 1,302 total. Wide stores 6,291,456 bytes of 16-bit
text, 6,291,456 of FP16 keys, 4,193,792 of FP16 summaries and
98,304 of 32-bit addresses per bank. That is 16,875,008 bytes.
All alternatives add 6,291,456 bytes of predecessor keys,
bringing the per-bank cost to 23,166,464 bytes. Model weights
and temporary work areas are excluded.

Batched seconds for four bank builds and all 15,360 queries,
on CPU and an RTX 4090. Charge each method for shared work.
Build includes materializing the bank and encoding its keys.
Search includes projection and routing. Views include packing
and mixing. Exclude corpus setup, archive checks, the privileged
reference, labels, analysis and disk I/O. Single timings, with
no randomized ordering or single-query latency claim.

| Method | Build | Search | Price | Views | Total |
|---|---:|---:|---:|---:|---:|
| Wide | 0.797 | 5.657 | 18.170 | 4.502 | 29.126 |
| Back | 0.972 | 5.537 | 17.975 | 4.499 | 28.983 |
| Adaptive | 0.972 | 5.639 | 18.039 | 4.506 | 29.156 |
| Broken | 0.972 | 5.632 | 18.087 | 4.503 | 29.195 |

These open stories have appeared before with shorter records.
Calibration used separate stories. The test concerns external
retrieval over two static layouts, one encoder checkpoint and
two hidden distances. It leaves longer interruptions, changes
in model weights and other domains open.

A concrete next test is to sum the two passage keys at build time.
This could give all 192 candidates the benefit of temporal context
at the original one-key storage cost. Check the effect on ranking
separately from changing the hierarchy.

## Reproduce

Use [the Makefile](Makefile) on GPU 1 with the F416 archives
and their verified dependencies in `DATA`, plus the original
TinyStories data47 and data48 shards. Set a fresh `OUT`. Run
`make test preflight` and check the registered gates before
`make run verify`. No training or closed exam access.

The first setup attempt stopped at a missing lookup for the F257
corpus path before calibration. Supplying that path restored
the original input check. The first admitted run (`4dac4ff3`)
then stopped on the first interrupted bank. The privileged
reference was incorrectly given all 32 hidden subwords as
well as the earlier passage. Therefore even correct retrieval
failed to reproduce its forecasts. The deployed arms had not
seen those words. We discarded the entire attempt, including both
uninterrupted banks. Its [run log](/home/user/data/research/llm-fundamentals/exp_00432/aborted/run.log)
and partial arrays are archived separately.

The repaired reference uses the same 224 visible input positions
as the pilot and checks them against every true stored source.
A test now changes all hidden and future words and requires
the visible context to stay fixed at both gaps. We repeated
qualification and the full comparison from scratch under the
same decision rule. Both raw panel shards, source windows and
bank memberships were verified. Four tests passed. On the
256 separate pilot stories recent cost 2.49484.
At gaps 0 and 32 the supplied sources cost 2.38028
and 2.37959 against 2.62541
and 2.63654 after rotating the records.
Both controls cleared the .02-bit separation requirement.

Known keys passed the exhaustive ranking check. Wide reproduced
the F416 search procedure on both calibration gaps. Damaging
later targets left the first prediction unchanged. A fresh
process reproduced the calibration, routes and predictions.
The CPU audit checked the confidence threshold, branches,
candidate orders, prices, mixtures, paired comparisons and
decisions.
