# F00107 · Can a cheap selector assign practice?

**Complete · 28 December 2026** · Source `exp/00107` (`bf46856e`) · [Plan](../tasks/00095-learning-routes.md) · [Training](../dev/learning_routes.py) · [Scoring](../dev/learning_score.py) · [Reproduce](Makefile)

**Table 25 passed during continued learning in both orders.** It used 37%
fewer prefix forecasts than full competition. The price on new passages
was 0.00258 and 0.00438 bits per character after 4,096 updates. Most of
that cost came from restricting access at test time. When all four children
could answer again, the differences shrank in magnitude to −0.00219
and +0.00065. Both old skills stayed within the 0.03 limit.

[Explore all six checkpoints](/home/user/data/research/llm-fundamentals/exp_00107/comparison.html) · [Scores and gates](/home/user/data/research/llm-fundamentals/exp_00107/summary.json) · [Matched winners and source checks](/home/user/data/research/llm-fundamentals/exp_00107/diagnostics.json)

## Does it matter when the extra children compete?

In [F101](../00101-frozen-tree/README.md) a Shakespeare specialist (S)
and a TinyStories specialist (G) each gave rise to two children. The
children specialized in ordinary spelling or **i** and **o** exchanged.
SG learned Shakespeare first and GS learned stories first.
[F102](../00102-flexible-routing/README.md)
found that a small table could restrict competition to one family on most
prefixes. This time the winning child also gets the update.

- **Free** asks all four children every time.
- **Table** starts with the pair favored by the lower table loss. On
  a close call it lets all four compete. The selector stays frozen.
- **Lag** starts with the same current pair but invites all four when the
  *previous* excerpt was a close call. It starts closed. Shuffling the
  stream makes the previous decision a weak cue to current uncertainty.
  This spends the same number of extra checks to within one opening. The
  counts matched exactly here.

Each excerpt starts a fresh context. Predict the first 32 targets from
one initial character and the actual preceding text. The eligible child
with the lowest cumulative loss wins, first index on ties. Score that
child on the next 96 targets before updating it on all 128. No other
child changes. All losses are in bits per character. Lower is better.
Unless labeled otherwise, paired results give SG then GS.

| Order | Training | Opened / 4,096 | Prefixes per excerpt | Pre-update loss | Updates to S0 / S1 / G0 / G1 | Seconds |
|---|---|---:|---:|---:|---|---:|
| SG | Free | 4,096 | 4.000 | 2.36422 | 1,081 / 913 / 1,019 / 1,083 | 99.18 |
| SG | Table | 1,038 | 2.507 | 2.36490 | 1,124 / 953 / 988 / 1,031 | 78.53 |
| SG | Lag | 1,038 | 2.507 | 2.37459 | 1,205 / 961 / 966 / 964 | 78.69 |
| GS | Free | 4,096 | 4.000 | 2.31839 | 1,095 / 1,057 / 1,015 / 929 | 100.29 |
| GS | Table | 1,035 | 2.505 | 2.31930 | 1,102 / 1,059 / 1,007 / 928 | 79.52 |
| GS | Lag | 1,035 | 2.505 | 2.33059 | 1,130 / 1,076 / 971 / 919 | 79.21 |

Table changed 177 and 112 winners relative to Free. It cost 0.00068
and 0.00091 more on the stream. It beat Lag by **0.00970 and 0.01129**
with 303 and 275 different winners. Each comparison includes the effects
of earlier assignments as the models diverge. Timing the checks well helped
online. The final Lag learners were close to the other two groups under
either common test rule.

## Did the different practice damage the weights?

Freeze every learner and cross the training and test rules on the same
2,048 unseen continuations. Columns set who may answer. Rows set who
received practice. Each value averages four equally sized conditions.

| Training | SG test Free | SG test Table | GS test Free | GS test Table |
|---|---:|---:|---:|---:|
| Start | 2.37767 | 2.38064 | 2.33432 | 2.33547 |
| Free | 2.32834 | 2.33357 | 2.28867 | 2.29208 |
| Table | 2.32615 | 2.33092 | 2.28933 | 2.29306 |
| Lag | 2.32768 | 2.33244 | 2.28983 | 2.29309 |

First keep the Free test rule and replace the Free learners with the Table
learners. That gives the **training effect**, including any change of
winner induced by the new weights. Next restrict access on these same
Table learners. That gives the **access effect**. The two add to the total
change from Free throughout to Table throughout. Gaps are calculated
before rounding. Positive means worse.

| Further updates | SG training | SG access | SG total | GS training | GS access | GS total |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0 | +0.00297 | +0.00297 | 0 | +0.00115 | +0.00115 |
| 128 | +0.00109 | +0.00242 | +0.00351 | +0.00002 | +0.00088 | +0.00090 |
| 512 | −0.00143 | +0.00541 | +0.00398 | +0.00206 | +0.00142 | +0.00348 |
| 1,024 | +0.00154 | +0.00588 | +0.00742 | +0.00091 | +0.00114 | +0.00205 |
| 2,048 | +0.00205 | +0.00530 | +0.00735 | −0.00112 | +0.00182 | +0.00070 |
| 4,096 | −0.00219 | +0.00478 | +0.00258 | +0.00065 | +0.00373 | +0.00438 |

Switch the order of the two changes. Restricting access to the Free
learners at 4,096 cost 0.00523 and 0.00340. Replacing those learners
with the Table learners then changed loss by −0.00264 and +0.00098.
The larger cost still came from access.

**Variation across passages.** Exploratory 95% bootstrap intervals at
4,096 use 4,000 draws with seed 2938. Resample 512 base excerpts within
each source, pairing both spellings and all policies. The intervals
describe these learners. Both orders share one seed and all passages.
The i/o exchange is artificial. Natural subtopics remain untested.

| Difference | SG interval | GS interval |
|---|---:|---:|
| Training | −0.00485 to +0.00019 | −0.00104 to +0.00244 |
| Access | +0.00092 to +0.00881 | +0.00058 to +0.00701 |
| Total | −0.00218 to +0.00747 | +0.00101 to +0.00793 |

**Exploratory check with winner IDs held fixed.** Even with Free access,
the two sets of weights selected different winners on 38 and 15 new tests.
Score both sets using the Free learners' winners. The training differences
shrank to −0.00036 and +0.00015. Fix the winners chosen by the Table
learners with all four eligible and the gaps were −0.00052 and
+0.00012. The mean cost of changing weights at identical assignments was
small. This does not exclude individual losses.

## Where did access hurt?

Final results by condition. Each row has 512 observations. Changed counts
compare the two **test** rules on the Table learners alone. A change helps
when restricting access lowers continuation loss. The last column compares
Table throughout against Free throughout.

| Order and passage | Test Free | Test Table | Changed | Helped | Hurt | Total change |
|---|---:|---:|---:|---:|---:|---:|
| SG Shakespeare | 2.54770 | 2.54587 | 10 | 6 | 4 | −0.00531 |
| SG Shakespeare i↔o | 2.58796 | 2.58425 | 11 | 8 | 3 | −0.00877 |
| SG Stories | 2.04574 | 2.05916 | 15 | 1 | 14 | +0.01485 |
| SG Stories i↔o | 2.12318 | 2.13441 | 18 | 3 | 15 | +0.00955 |
| GS Shakespeare | 2.49549 | 2.49674 | 4 | 1 | 3 | +0.00069 |
| GS Shakespeare i↔o | 2.56815 | 2.57007 | 9 | 4 | 5 | +0.00412 |
| GS Stories | 2.03513 | 2.04190 | 12 | 2 | 10 | +0.00625 |
| GS Stories i↔o | 2.05855 | 2.06353 | 14 | 5 | 9 | +0.00647 |

**New stories accounted for 29 of 36 harmful changes in SG and 19 of 27
in GS.** A [post hoc check](../dev/inspect_learning.py) used source labels
after scoring. When Table displaced a winner descended from the passage's
own source, 36/36 changes hurt in SG and 27/28 in GS. When Table restored
the matching family, 18/18 and 11/11 helped. A source match is a useful
diagnosis here. Source labels were unavailable to the router.

### Original skills

Signed changes from the frozen [F64](../00064-local-split/README.md) pair
on its two original end probes of 256 passages each. The baseline uses [F102](../00102-flexible-routing/README.md)'s
archived forecasts on those passages. Positive means worse.
The first row gives the pair's absolute losses for reference.

| Training / test | SG old S | SG old G | GS old S | GS old G |
|---|---:|---:|---:|---:|
| Original pair | 2.65384 | 1.96503 | 2.61183 | 1.95688 |
| Free / Free | −0.04571 | −0.01260 | −0.06437 | −0.02807 |
| Table / Free | −0.05507 | −0.01177 | −0.06408 | −0.02600 |
| Table / Table | −0.06222 | −0.00232 | −0.06199 | −0.02754 |

Neither Table evaluation exceeded the limit at any checkpoint. The largest
excess over the original pair was +0.02154 and over Free throughout was
+0.01242, both on SG old stories before further practice. At the end SG
old stories still cost 0.01028 more than Free throughout, despite improving
slightly over the original pair. Ordinary passages stayed in the training
mix. Long absences remain untested.

## Cost and decision

The [plan](../tasks/00095-learning-routes.md) required Table to beat Lag
on the stream, stay within +0.03 of Free there and pass the same margin on
mean new loss and each old probe under both test rules at 4,096. The old
probes also had to stay within +0.03 of F64. The maximum mean was 3.2
prefix candidates on both training and new tests. **All checks passed
in each order.** Keep Table 25 as a candidate for selective training on
mixed streams. Keep Free as the quality control.

- Table actually ran 10,268 and 10,262 training prefixes versus 16,384 for
  Free. Including one full winner pass per excerpt, this scored 852,864
  and 852,672 target positions versus 1,048,576 before backpropagation.
  Every arm made 4,096 updates. On the new tests Table would run 2.475
  and 2.472 candidates on average. The offline audit scored all four
  children on all 2,560 probes at all six checkpoints for each arm.
- Four children have 8,994,816 FP32 weight bytes plus 17,989,632 bytes
  for two optimizer moments, excluding clocks and working memory. Table
  and Lag add 326,592 bytes of float64 tables plus a symbol index and
  threshold. The original parents need no forward passes during learning.
- The training times above exclude the first 128 updates, probe scoring,
  file I/O and initialization. Each timed block includes routing, the
  winner's second pass rebuilding the prefix, update and logging to memory.
  Rotate arm order every 128 excerpts with GPU synchronization at each end.
  Table cut time by 20.8% and 20.7% in the first run and by 20.7% and
  20.6% in the repeat. These timings are specific to sequential candidate
  calls on one RTX 4090.

**Next proposal.** On the same frozen children, try opening the other
pair when even the better of the two selected children has high prefix
loss. Can that restore access to missed story specialists?
Set thresholds on earlier training prefixes. Compare against Table 25
at matched extra checks on fresh probes, counting repairs and newly
harmful exclusions on both sources. This test leaves the number of
children fixed.

## Inputs and verification

Start from [F101](../00101-frozen-tree/README.md)'s final Tree, seed 2701, after
4,096 updates. Restore the four children, their AdamW moments and clocks
separately for every arm. Continue at 0.0001. Rebuild F102's conditional
character tables from 3,072 F101 training prefixes grouped by frozen
parent choice. Use the next 1,024 to set the 25th percentile of absolute
table loss gaps. The lower table loss identifies the preferred
pair. Open both pairs on a gap at or below the threshold. The cutoffs
match F102 at 0.21797 and 0.22096 bits per character. Never refit.

The [data builder](../dev/learning_text.py) used seed 2937 and F101's
Gutenberg 100 grid. For G it sampled distinct GPT-4 TinyStories records
from data03 rows 60,002 through 64,912. Rejecting 48-character matches
against the F64 lineage, F101, F102 or selected passages excluded 985 S
and 89 G candidates across both spellings. Shuffle 1,024 ordinary and
1,024 exchanged excerpts per source together. Each base passage appears
once in practice. New tests use both spellings of 512 other excerpts
per source. Only the evaluator sees labels. The closed exam stayed sealed.

With the topic environment, data00, data03, F101 and F102 archives, from
this directory use a fresh output directory for each run.

```sh
export OUT=/tmp/f107-first
make test run score verify page
make test run score verify page OUT=/tmp/f107-second
make compare REPEAT=/tmp/f107-second
```

Plan `f6a7a2de`, first run `2ae7ef26` with checked local copies
`TREE=/tmp/f101 FIXED=/tmp/f102`. Python 3.12.3, NumPy 2.4.2, PyTorch
2.10.0+cu128. [Seven tests](../dev/test_learning_routes.py) include
conditional model calls, ties, the gate and a winner update matching
F101 exactly. The [separate scorer](../dev/verify_learning.py)
[verified](/home/user/data/research/llm-fundamentals/exp_00107/verify.log)
all 24,576 online decisions and 36 frozen evaluations under both rules.
It reconstructed the stream from the recorded offsets, rebuilt both
tables, checked optimizer clocks and hashes, replayed 10,485,760
initial and final GPU losses exactly and checked 24,576 CPU target
losses within tolerance. The [offline viewer](../dev/learning_page.py)
passed [all 84 selections at ten widths](/home/user/data/research/llm-fundamentals/exp_00107/browser.log)
from 320 to 1,280 pixels.

The [clean reproduction](/home/user/data/research/llm-fundamentals/exp_00107/repeat.log)
at `bf46856e` used the original F101 and F102 archives. It
[matched](/home/user/data/research/llm-fundamentals/exp_00107/compare.log)
all nine array archives, model and optimizer digests at all 36 checkpoints,
scores, intervals, diagnostics and decisions. Times varied. The topic CUDA
suites and seven experiment tests passed before and after training.
This was a same-seed reproduction and a self-review with separate scoring code.
[Source checksums](/home/user/data/research/llm-fundamentals/exp_00107/source.sha256)
cover the runner, dependencies, scorer, verifier, viewer, Makefile and plan.
