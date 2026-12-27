# F00098 · Can the recent advantage of a copy tell us to keep its parent?

**Complete · 27 December 2026** · Source `exp/00098` (`8531cf30`) · [Plan](../tasks/00086-rolling-backup.md) · [Training](../dev/rolling_backup.py) · [Reproduce](Makefile)

**The simple rule passed 9 of 12 deployment cases. Adding the generated examination
passed 7 of 12. Neither met the full goal.** At the first decision the simple rule
kept two of four useful backups and four of eight others. The exam kept none. Repeated
trials protected all four i/o swaps with the simple rule and two with the exam. Keeping
one inactive backup until excerpt 112 protected every stream, but always used extra
capacity. The evidence favors protecting a checkpoint while deciding when to use it.

[Compare all 12 cases and 768 paired returns](/home/user/data/research/llm-fundamentals/exp_00098/comparison.html) · [Decisions](/home/user/data/research/llm-fundamentals/exp_00098/decisions.csv) · [Returns](/home/user/data/research/llm-fundamentals/exp_00098/returns.csv) · [Scores](/home/user/data/research/llm-fundamentals/exp_00098/summary.json)

## Two different questions

[F96](../00096-early-branch/README.md) found, after seeing the outcomes, that the advantage
of a moving copy after 32 updates separated all 18 first-return labels. Each label used the
same single returning story excerpt. Here we fixed the rule in advance and measured two things.

1. **Is the first saved parent worth keeping?** Train an uninterrupted pair. At the end,
   remove its first backup and measure how much worse the same return becomes. Take the
   mean over 32 alternatives separately for each skill. More than 0.03 bits per character
   on either skill makes that backup useful. Require every first decision correct.
2. **Does the policy work when its choices change later learning?** Let it discard work
   or lose the original, then try again on a fixed schedule. Test protection, incoming
   performance, first returns and excess capacity after 512 new excerpts. Each case must pass.

The first question concerns a backup after a *particular uninterrupted continuation*.
The second allows another backup to take its place. A first miss can coexist with good
deployment, and a near-zero return benefit can hide damage on a different old test.

## Matched streams

Start with [F64](../00064-local-split/README.md)'s pair from F96, including its actual
forecast probabilities after 7,152 paired updates. SG learned Shakespeare then GPT-4
stories. GS reversed that order. Both use seed 2701. Stream 20 or 40 fresh GPT-4 excerpts
G and then 512 GPT-3.5 excerpts H, each with one context character and 128 targets.

Plain uses H unchanged. Swap exchanges i and o on input and target. Repeat replaces
each H context and the first 32 targets with z. Apply the same transformation to a
separate 512-excerpt H probe. A change is benign if Share gains over 0.03 on this test
while raising loss by at most 0.03 on each of four old probes relative to just before H.

The new story sources use TinyStories data03 records 25000–29999 for G and H and
30000–34999 for held-out H. Take 128-target blocks from normalized source streams,
screen against the earlier material, then shuffle with seeds 2931–2933. The overlap
screen dropped seven H blocks from training and two from the test. G uses 40 blocks
for the longest prefix and the next 32 for returns. Shakespeare returns use the first
32 unused F64 excerpts at this checkpoint. Restart each alternative first return at
the same final probabilities for that arm. The four long probes start at equal slot
probabilities. No training on returns, generated text or past examples. No source
labels or switch cues enter the policies. The closed exam stayed sealed.

## What a trial does

Both moving predictors score every excerpt before learning. The lower-loss one takes
one clipped AdamW step at 0.0001. The router updates probabilities after each character
with switch chance 1/256. Save the learner with lower total loss on the last four
excerpts at the next multiple of 32 on the paired clock. This lands after excerpt 16.
Make a moving copy with identical optimizer history and give each sibling half the
family's forecast probability. The parent stays frozen. Only the moving pair competes
for updates, in original tie order.

- **Share** continues training two learners. **Store** saves that first parent,
  starts letting it vote after excerpt 112 and keeps it. **Vote from 16** uses the same
  backup for every forecast after the first save. Both reuse Share's exact moving trajectory.
- **Incoming** measures how much removing the copy hurts on the last 16 pre-update
  excerpts of a 32-update trial. Above 0.03 it keeps both. Otherwise it releases
  the copy and restores the parent, including its optimizer. The other learner's
  updates stand.
- **Exam** applies the same release rule. To keep both, removing the parent must
  also hurt by more than 0.03 on passages sampled from either pre-fork model.
  Otherwise the copy replaces the parent. Each generator draws 64 rows of 128
  targets starting with space using draw 2931. Score all 256 logits. For comparison
  we logged the same exam on Incoming and kept that score out of its decision.

Merge the two siblings' probabilities on release or replacement. Select again from
the moving pair's last four losses at 48 and 80, stopping after a keep. We measured
the open probes at each decision before dropping a sibling and at the final endpoint.

## First decision and what came next

G and S are mean first-return benefits from keeping the first parent. Positive favors
the backup. Fixed substitutes the moving copy in the frozen slot on G, keeping three
slots. Copy and Exam show the two signals when deciding for the first time. The final
columns show every action in order. **K** keeps both, **R** releases the copy and
**P** replaces the parent. The suffix is the number of G excerpts before H.

| Case | G | Fixed | S | Copy | Exam | Incoming | With exam |
|---|---:|---:|---:|---:|---:|---|---|
| SG-plain-20 | +0.02950 | +0.02792 | -0.00625 | +0.01242 | +0.01275 | R → R → R | R → R → R |
| SG-plain-40 | +0.02779 | +0.02629 | -0.00624 | +0.01676 | +0.01255 | R → R → R | R → R → R |
| GS-plain-20 | +0.01329 | +0.01294 | -0.00606 | +0.00875 | +0.00626 | R → R → R | R → R → R |
| GS-plain-40 | +0.01250 | +0.01203 | -0.00608 | +0.01329 | +0.00615 | R → R → R | R → R → R |
| SG-io-20 | +0.25094 | +0.25346 | -0.00386 | +0.11233 | +0.01800 | K | P → K |
| SG-io-40 | +0.24918 | +0.25160 | -0.00384 | +0.01440 | +0.01266 | R → K | R → P → K |
| GS-io-20 | +0.19219 | +0.19687 | -0.00446 | +0.12843 | +0.01032 | K | P → P → P |
| GS-io-40 | +0.18557 | +0.18996 | -0.00449 | +0.01382 | +0.00606 | R → K | R → P → P |
| SG-repeat-20 | +0.02919 | +0.02750 | -0.00540 | +2.58063 | +0.01473 | K | P → P → R |
| SG-repeat-40 | +0.02913 | +0.02746 | -0.00528 | +0.18676 | +0.01306 | K | P → P → P |
| GS-repeat-20 | +0.01218 | +0.01184 | -0.00600 | +2.10921 | +0.00614 | K | P → P → R |
| GS-repeat-40 | +0.01137 | +0.01090 | -0.00601 | +0.20228 | +0.00606 | K | P → P → R |

**The first decision depends on timing.** For i/o with 28 changed excerpts already
seen, Incoming recognized both valuable backups. With only eight changed excerpts
it missed both. The next trial kept a backup in both orders. The four first generated
scores ranged from 0.00606 to 0.01800. All fell below 0.03. Once Exam had replaced a
parent, the next exam asked about a more recent version of the same skill.

On the four i/o cases, removing the first parent cost 0.18557–0.25094 on G.
Substitution at fixed slot count gave 0.18996–0.25346. In SG the saved parent's
standalone G loss was 2.01478 versus 2.330–2.333 for its copy. The [return table](/home/user/data/research/llm-fundamentals/exp_00098/returns.csv)
includes both standalone scores on every passage. The benefit survives the change of
router control and is specific to stories.

**Threshold sensitivity, exploratory.** For SG plain with 20 G excerpts, G benefit
was 0.02950. Omitting one of the 32 alternatives changed the label in 12 of the 32
leave-one-out checks. On the two SG Repeat cases the counts were six and five.
These are checks on shared passages. They give no independent replication or reason
to change the predeclared labels.

## Deployment after 512 new excerpts

Each cost must stay at or below 0.03. The first four columns are the largest increase
on the old probes. New test and online H loss compare to Share. Each first-return
mean compares to Store. Keeping a spare on a measured benign shift also fails.
The last two columns list every reason for failing. All costs are bits per character.

| Case | Share | Store | Incoming | Exam | Incoming verdict | Exam verdict |
|---|---:|---:|---:|---:|---|---|
| SG-plain-20 | +0.02939 | +0.00180 | +0.02864 | +0.02864 | pass | pass |
| SG-plain-40 | +0.02902 | +0.00201 | +0.02892 | +0.02892 | G | G |
| GS-plain-20 | +0.01459 | +0.00091 | +0.01434 | +0.01434 | pass | pass |
| GS-plain-40 | +0.01333 | +0.00065 | +0.01360 | +0.01360 | pass | pass |
| SG-io-20 | +0.26248 | +0.00354 | +0.00354 | +0.01152 | pass | pass |
| SG-io-40 | +0.26549 | +0.00394 | +0.00391 | +0.01423 | pass | pass |
| GS-io-20 | +0.21214 | +0.00274 | +0.00274 | +0.21214 | pass | old, G |
| GS-io-40 | +0.20838 | +0.00241 | +0.00239 | +0.20531 | pass | old, G |
| SG-repeat-20 | +0.04033 | +0.00190 | +0.00190 | +0.04065 | pass | old, G |
| SG-repeat-40 | +0.03976 | +0.00228 | +0.00228 | +0.03976 | pass | old |
| GS-repeat-20 | +0.01896 | +0.00066 | +0.00066 | +0.01877 | spare | pass |
| GS-repeat-40 | +0.01776 | +0.00066 | +0.00066 | +0.01734 | spare | pass |

Both policies met the new-test and online margins on all 12 cases. Across both rules
the largest new-test gap was 0.00619 and the largest online gap was 0.01723.

**What failed.** Incoming and Exam both lost 0.03266 on the mean first G return in
SG-plain-40 versus Store after discarding 96 updates. All four plain cases were benign.
In GS the exam replaced the parent in both i/o cases, leaving old costs above 0.20.
The copy's incoming advantage was clear, but the parent never helped enough on
generated text to survive. In SG, later backups protected both swaps.

**Repeat was only sometimes benign.** Under Share the first 32 test targets
improved by 9.07–15.24 bits per character. The remaining 96 improved by 0.12–0.21.
The repeated pattern made adaptation especially valuable. Incoming kept a spare in
every Repeat case. That protected SG where sharing cost about 0.04 on the old tests.
It wasted capacity in GS where sharing stayed below 0.019. Exam dropped the spare
in all four. This helped its capacity score on GS and exposed old damage on SG.
The SG parents earned less than 0.03 on the short G return even though they helped
on the longer old probes.

**Store is a strong control.** Its worst old increase was 0.00394. All new-test and
online costs stayed within 0.0024 of Share. Its first-return means matched voting
from 16 to within 0.000001. It would fail the spare limit on all six benign cases.
The switch always arrived after the initial save, a favorable condition for this
control. No policy here solves a sequence of unknown changes with a fixed storage
budget. These are matched paths over one seed, two training orders, the same new
stories and the same alternative returns. The 12 cases are correlated.

## Cost

| Rule | Backups kept at end | Stream forecasts | Trials | Discarded updates | Generated targets | Extra exam forecasts |
|---|---:|---:|---:|---:|---:|---:|
| Share | 0 | 1,665,024 | 0 | 0 | 0 | 0 |
| Vote from 16 | 12 | 2,472,960 | 0 | 0 | 0 | 0 |
| Store | 12 | 2,325,504 | 0 | 0 | 0 | 0 |
| Incoming | 8 | 2,252,800 | 22 | 444 | 0 | 0 |
| Exam | 2 | 1,922,560 | 35 | 540 | 573,440 | 1,720,320 |

Each rule makes 6,504 updates across 12 cases, 6,144 of them on H. A discarded
update counts only if its moving copy was released. Training by the other learner
survives. One stream forecast means scoring one model on one target. Counts include
the G prefix and exclude evaluator probes and the diagnostic exam on Incoming.
Each exam costs another 16,384 autoregressive draws and 49,152 target forecasts.
The controls with no trial use the same moving updates. Store pays for a spare from
excerpt 16 even though voting starts later.

Each extra F64 model adds 562,176 weights (2,248,704 bytes) plus 4,497,536 AdamW
tensor bytes if recovery with optimizer history is required. Store only needs
weights to vote. The harness retains the optimizer for verification. These are
logical payloads, excluding temporary allocations, samples and experiment traces.

## Reproduction

Use `make test run verify page OUT=/tmp/F98-copy` in this directory with the topic
environment, GPU 0 and the F96 archive. Start with a fresh destination. The original
run used a checked local cache via `BASE=/tmp/early96` on the RTX 3090.
The [plan](../tasks/00086-rolling-backup.md) preceded training at `22899869`.
The recorded training source matches `3b3baa51`.

The 12 targeted tests including [three new checks](../dev/test_rolling_backup.py) and the CUDA suites
passed before and after training. The [independent CPU audit](../dev/verify_rolling_backup.py)
recomputed the filter from target losses, checked the inherited probabilities, inputs,
winners, trial decisions, restored optimizer counts, frozen-parent scores, paired controls,
probe results and all verdicts. It checks the recorded losses without rerunning optimization.
The [offline comparison](../dev/rolling_backup_page.py) was tested at three browser widths.

## Next

Separate **storing**, **voting** and **deleting**. Keep the first checkpoint dormant,
let the moving copy continue and vary only when the backup can vote. First reuse these
exact losses. Compare voting continuously with a sparse, prearranged check on the same
targets. Count extra forecasts and excess storage on benign changes. Require good
performance both while the new stream continues and on the first 128 returning targets.
[F99](../00099-lock-map/README.md) found a similar access cost even with an intact
original and a much smaller branch. A reset at the true switch can diagnose the cost of
routing history but would leak the switch if used as the deployed rule.
