# F00100 · When should a saved predictor vote?

**Complete · 27 December 2026** · Source `exp/00100` (`c1d0f2aa`) · [Plan](../tasks/00088-backup-access.md) · [Backup schedule](../dev/access_backup.py) · [Routing probabilities](../dev/access_prior.py) · [Reproduce](Makefile)

**Getting a stored skill to vote once was insufficient.** After the spelling changed
back, the backup voted on 499 of 512 returns across timing conditions. It went quiet
again on 226 of those returns. About as much loss accumulated after it went quiet
as before it first voted. A separate test kept all predictors active. Changing only
their starting probabilities at a known switch brought all eight spelling comparisons
inside the target. With the switch hidden, gradual probability adjustment passed four.

[Explore the vote timeline and probability comparisons](/home/user/data/research/llm-fundamentals/exp_00100/comparison.html) · [Activation costs](/home/user/data/research/llm-fundamentals/exp_00100/activation.csv) · [Timing](/home/user/data/research/llm-fundamentals/exp_00100/timing.csv) · [Probabilities](/home/user/data/research/llm-fundamentals/exp_00100/probability.csv)

## One question with two controls

Can a predictor use an intact old skill promptly while keeping the benefits of new
learning? We changed participation in [F98](../00098-rolling-backup/README.md) and
routing probabilities in [F99](../00099-lock-map/README.md). All candidates within
each comparison supplied identical forecasts across rules. Online predictions follow
the original learning trajectory. We made no new updates. The systems and passages
differ between the two studies, so compare scores within each.

SG learned Shakespeare (S) then GPT-4 stories (G), GS the reverse. H denotes new
GPT-3.5 stories. For each test, start 32 alternative excerpts separately at the same
end-of-stream state. G and S are returns. H uses the first 32 held-out excerpts with
the new spelling unchanged. Measure cumulative loss after 8, 32, 64 and 128 targets.
All losses are in bits per character, lower is better. Both archives share seed 2701.
The open tests support development. The closed exam stayed sealed.

## A. Can the backup stay dormant most of the time?

[F98's first backup](../00098-rolling-backup/README.md#what-a-trial-does) was saved
16 excerpts into a stream of 20 or 40 G excerpts followed by 512 H. Each case below
names the order, change to H and G prefix length. Repeat sets the context and first 32
targets of each H excerpt to z. The original pair keeps learning in the archived stream.
Only the moving pair can win updates, which allows matched comparison of these votes.

- **Always** votes with all three from the save onward. **Never** retains the pair.
- **Clock** activates the backup for 16 of every 32 targets.
- **Check** scores the backup on eight of every 32 targets. If it beats Never by
  over 0.03 on those eight, it votes for the following 32. Otherwise it sleeps.
  A sleeping probe cannot vote on the same targets. An active probe costs once.

Carry the probabilities, clock and outstanding decisions over every boundary. On
activation halve the moving sibling's probability and give the other half to the backup.
On deactivation merge them. Retain the switch probability of 1/256 after each target.
The same two forecasts supply Never's score without additional model calls.

For each case average offsets 0, 8, 16 and 24 after the save. Require mean 128-target
G, S and H costs and stream H cost within 0.03 of Always, using at most half the
backup forecasts on stream H. To prefer Check it must pass all cases, beat Clock
on mean G loss after i/o and use no more backup forecasts overall on stream H.

**Both sparse rules passed 8/12. Both missed only G after i/o.** Check failed all
16 individual offsets across the four conflicts. Table entries are costs relative
to Always. Worst columns show the most expensive Check phase for that measure.
Paid counts every backup forecast on stream H as a percentage of Always.

| Case | Clock G | Check G | Worst phase G | Check S | Check H | Stream H | Paid | Worst paid |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SG-plain-20 | +0.01038 | +0.01059 | +0.01423 | -0.00512 | +0.00137 | +0.00200 | 48.86% | 49.72% |
| SG-plain-40 | +0.00940 | +0.00990 | +0.01382 | -0.00512 | +0.00106 | +0.00204 | 49.12% | 49.65% |
| SG-io-20 | +0.13036 | +0.06953 | +0.07690 | -0.00597 | +0.00261 | +0.00253 | 36.30% | 36.76% |
| SG-io-40 | +0.12897 | +0.06943 | +0.07629 | -0.00593 | +0.00251 | +0.00254 | 36.70% | 37.22% |
| SG-repeat-20 | +0.01016 | +0.00897 | +0.01137 | -0.00477 | +0.00158 | +0.00279 | 40.45% | 41.74% |
| SG-repeat-40 | +0.01047 | +0.00925 | +0.01063 | -0.00470 | +0.00166 | +0.00273 | 40.50% | 41.81% |
| GS-plain-20 | +0.00386 | +0.00604 | +0.00728 | -0.00549 | +0.00016 | +0.00049 | 46.41% | 46.90% |
| GS-plain-40 | +0.00368 | +0.00561 | +0.00646 | -0.00550 | +0.00005 | +0.00057 | 46.87% | 47.71% |
| GS-io-20 | +0.10491 | +0.05183 | +0.06316 | -0.00690 | +0.00143 | +0.00223 | 35.18% | 35.66% |
| GS-io-40 | +0.10014 | +0.04978 | +0.06082 | -0.00691 | +0.00128 | +0.00232 | 35.71% | 36.43% |
| GS-repeat-20 | +0.00308 | +0.00494 | +0.00549 | -0.00403 | +0.00027 | +0.00156 | 41.04% | 41.66% |
| GS-repeat-40 | +0.00281 | +0.00468 | +0.00512 | -0.00404 | +0.00017 | +0.00153 | 41.17% | 41.96% |

### Where the return loss accumulated

Mean G loss after i/o, pooling four cases and averaging phases equally.

| Rule | 8 targets | 32 | 64 | 128 | Stream H backup cost | Return G backup cost |
|---|---:|---:|---:|---:|---:|---:|
| Always | 2.50118 | 2.22366 | 2.09778 | 2.04626 | 100% | 100% |
| Never | 2.51281 | 2.34049 | 2.28739 | 2.26546 | 0% | 0% |
| Clock | 2.47211 | 2.24922 | 2.18523 | 2.16236 | 50% | 50% |
| Check | 2.51281 | 2.27968 | 2.15275 | 2.10641 | 35.97% | 74.39% |

Check beat Clock by 0.05596 at 128 but trailed Always by 0.06014. Among the
499 returns with a vote, the median wait was 24 targets. None began with a vote.
The 512 observations reuse 32 G passages under four earlier histories and four offsets.

**Exploratory breakdown.** Subtract Always's loss from Check's on each target and
sum within three sets, dividing each sum by all return targets. Before the first
vote, including all 13 returns without a vote, the contribution was +0.02878.
During voting it was +0.00327. After voting began, later inactive stretches added
+0.02809. This partitions the observed gap. A longer active period would change
later probabilities, so these numbers cannot predict its effect directly.

### What the savings cost

Across all 12 streams and four phases, Check paid for 1,306,296 of 3,145,728
possible H backup forecasts (41.53%) and voted on 22.03% of targets. Clock paid
for 1,572,864 (50%). With both moving models always active the total reduction for
Check versus Always was 19.49%. Check used 63.55%, 39.28% and 39.78% of the backup
forecasts on G, S and H visits, respectively. None of the rules saved any storage
for this comparison. The backup still occupies 2,248,704 weight bytes. These are
logical target counts. Actual inference might require rebuilding the context cache.

In 5,704 of 21,653 enabled 32-target windows fully inside H, Check cost over
0.03 more than Never. This includes 2,472 of 4,793 on i/o. These comparisons include
differences in prior history. They do not identify the causal cost of an individual
activation. Across cases the largest average increase over Always on the whole H
stream was 0.00279 for Check and 0.02238 for Clock.

## B. Can an intact specialist recover probability quickly?

The second control runs all three predictors for every target. Rebuild F99's original
story specialist, its other original and the branch at 512. **Small** uses a locked
27-index translation plus 3,072 private values. **Full** uses 562,176 private weights.
The Frozen control duplicates the story specialist. Training assignments had been
supplied. The 512-excerpt history uses each original pre-update branch forecast.

- **Carry** reproduces F99. Start the history at ¼, ½, ¼. Keep the final probabilities.
- **Reset** uses Carry's history but restores those starting probabilities on entering
  each test, including H. Only this diagnostic knows the boundary.
- **Diffuse** moves 1/32 of the way back to those starting probabilities after every
  ordinary transition throughout history and testing. No switch indication is needed.

On exchanges require improvement over Carry and G loss at most 0.03 above Frozen
with Carry. On every case require online and H continuation costs within 0.03 of
the same branch with Carry. Also inspect plain G. **Reset passed all eight exchange
comparisons. Diffuse improved all eight but passed four, all GS.** The probability carried into
the visit accounts for much of the excess loss. Reset is unavailable in ordinary operation.

The first three columns of numbers are G costs over Frozen with Carry. The fourth
compares Diffuse with Frozen using Diffuse too. The last two give Diffuse minus Carry
on the same branch for H continuations and the online stream.

| Order | Text | Branch | Carry | Reset | Diffuse | Diffuse vs own Frozen | ΔH | Δstream |
|---|---|---|---:|---:|---:|---:|---:|---:|
| SG | plain | Small | -0.00078 | +0.00267 | +0.00389 | -0.00236 | +0.01454 | +0.00786 |
| SG | plain | Full | -0.01326 | -0.00927 | -0.00855 | -0.01480 | +0.01331 | +0.01048 |
| SG | i↔o | Small | +0.03695 | +0.01245 | +0.03458 | +0.02945 | +0.02940 | +0.02096 |
| SG | i↔o | Full | +0.03578 | +0.01210 | +0.03280 | +0.02766 | +0.02115 | +0.02330 |
| SG | r↔s | Small | +0.04236 | +0.01814 | +0.04062 | +0.03436 | +0.02616 | +0.01931 |
| SG | r↔s | Full | +0.04101 | +0.01659 | +0.03787 | +0.03161 | +0.02156 | +0.01915 |
| GS | plain | Small | -0.00183 | +0.00173 | -0.00355 | -0.00139 | -0.00303 | -0.00223 |
| GS | plain | Full | -0.01420 | -0.01095 | -0.01497 | -0.01282 | +0.00337 | +0.00242 |
| GS | i↔o | Small | +0.03543 | +0.01597 | +0.02429 | +0.02674 | +0.02605 | +0.02037 |
| GS | i↔o | Full | +0.03683 | +0.01516 | +0.02338 | +0.02582 | +0.02406 | +0.02309 |
| GS | r↔s | Small | +0.04190 | +0.01735 | +0.02982 | +0.03165 | +0.01676 | +0.01622 |
| GS | r↔s | Full | +0.03991 | +0.01671 | +0.02691 | +0.02874 | +0.01762 | +0.01857 |

On exchanges Carry gave the adapted or full branch 95.8–98.1% of the first vote,
versus 77.4–87.9% with Diffuse and 25% with Reset. Reset lowered G loss by
0.01946–0.02455. Diffuse lowered it by 0.00174–0.01345 while raising H continuation
loss by 0.01676–0.02940. Its largest online cost was 0.02330. On unchanged plain
stories all four learned branches stayed within the margin on G as well.

**The comparator matters.** Using the same rule on Frozen changes Diffuse's G count
from four to five of eight. The planned comparison holds the reference score fixed.
Either way, neither small nor full meets the margin consistently. Even Reset leaves a
0.01210–0.01814 cost over Frozen with Carry on exchanges. Keeping the old specialist
unchanged does not guarantee instant access to its skill.

## Verification and reproduction

From this directory run `make test run verify page OUT=/tmp/F100-copy` with the
topic environment, GPU 1 and F64, F98 and F99 archives. Use a fresh destination.
The run used checked local copies with `BASE=/tmp/f96seed`,
`BACKUP=/tmp/f98-run` and `LOCK=/tmp/access100-prior/input`. The [plan](../tasks/00088-backup-access.md) was
committed at `368c8a4f`. Both recorded scorer hashes match `46401bb9`.

All eight [schedule](../dev/test_access_backup.py) and [probability](../dev/test_access_prior.py)
tests and the topic CUDA suites passed. The [independent CPU replay](../dev/verify_access.py)
checked source digests, shadow checks, costs, eligibility, per-target vote masks, delay,
passage means, phase summaries and verdicts. All 18 F99 carried priors and 576 G scores
matched the original. F99 inputs were reconstructed using the original hash-checked code.
The auditor used saved losses without repeating frozen inference or regenerating H.
A second run in an empty directory reproduced all 25 result files byte for byte,
including both summaries and the viewer. The [offline comparison](../dev/access_page.py)
passed checks for 144 combinations of
history, phase and visit and 18 branch selections at each of three browser widths.

## Next

Test whether the backup switches off too readily. Keep the same eight-target checks.
Require two consecutive losses before sleeping and compare with today's one-loss rule.
Hold the 50% stream budget and the 0.03 quality limit fixed. Score time before first
activation and later interruptions separately. This isolates whether staying awake
helps without using switch labels or changing any predictor.
