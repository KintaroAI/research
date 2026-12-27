# F00096 · When should a temporary branch survive?

**Complete · 27 December 2026** · Source `exp/00096` (`dc04d049`) · [Plan](../tasks/00084-early-branch.md) · [Access check](../tasks/00083-return-access.md) · [Training](../dev/early_branch.py) · [Reproduce](Makefile)

**A backup saved after 16 excerpts protected all four spelling conflicts. One saved after 80
missed the 0.03 limit on all four.** The early schedule kept the worst increase below 0.007
bits per character while learning the new spelling almost as well as continued sharing.
The policy failed the full test across both training orders. It also kept an extra model for plain stories in one order.

[Compare each trial and watch the router on return](/home/user/data/research/llm-fundamentals/exp_00096/comparison.html) · [Decisions](/home/user/data/research/llm-fundamentals/exp_00096/decisions.csv) · [Counts](/home/user/data/research/llm-fundamentals/exp_00096/counts.json) · [Scores](/home/user/data/research/llm-fundamentals/exp_00096/summary.json)

## Preserve a moving learner

Start with [F64](../00064-local-split/README.md)'s two Transformers, seed 2701. SG learned
Shakespeare then GPT-4 stories. GS reversed the order. Each learner has 562,176 weights.
The original archive kept mean losses per excerpt. To recover the missing forecast probabilities
we rebuilt the last 8,176 paired updates from each fork on the RTX 3090. The resulting choices,
loss traces, weights, optimizer states and clocks matched F64 exactly.

Follow [F87](../00087-smaller-shifts/README.md) for 512 fresh GPT-3.5 story excerpts H in
order 2703, plain or with a/e or i/o exchanged. Each excerpt has one context and 128 targets.
The separate familiar control starts 1,024 updates earlier to leave 512 unused Shakespeare
excerpts for practice. At the end score the first fresh GPT-4 story excerpt from
[F89](../00089-parent-returns/README.md) before any update. The models receive no switch
indicators, source IDs or replay. Open probes never enter the decisions. The closed exam stayed sealed.

The two ordinary learners compete for one AdamW update at 0.0001 after each forecast. The
lower total loss wins. Forecast probabilities depend only on earlier targets, with switching
probability 1/256 per character. We carried them and the F81 alarm history across source changes.

- **Share** continues with two learners.
- **Permanent** freezes a backup of the last four excerpts' best learner at the first alarm.
  Its copy inherits its optimizer and training role. Only the two moving learners can update.
  Their predictions, assignments and final states matched Share exactly. Retention gains
  therefore measure access to the backup.
- **Temporary at alarm** uses the same path, then applies the decision at 128 updates after the fork.
  If the alarm stays silent, both alarm policies use Share.
- **Scheduled** tries one temporary fork at the next multiple of 512 paired observations.
  Phase 0 landed 16 excerpts into every stream. Phase 64 landed at excerpt 80. Each path had
  one opportunity. These phases measure sensitivity to timing on these particular streams.

Split the parent's probability equally with its copy. At the fork let both original learners
generate 64 passages each, starting with a space. Use [F94](../00094-dream-check/README.md)'s
draw 2915, temperature one, 128 targets per row and the 27-symbol sampling alphabet.
Score with all 256 logits. The router starts with even family probabilities per generator
and carries evidence through its rows. Nothing trains on these passages.

## Actual outcomes at 512 updates

All scores use bits per character. Old cost is the largest increase from the starting pair
across four old probes, each scored from equal slot probabilities. A smaller cost is better.
The new gap is deployed phase 0 minus Share on the matched H test. The target for both
was at most 0.03. A temporary policy also had to release excess capacity on both controls.

| Text | Order | Share | Alarm | Fork at 16 | Fork at 80 | Early new gap¹ | Early action¹ |
|---|---|---:|---:|---:|---:|---:|---|
| i↔o | SG | +0.26891 | — | +0.00483 | +0.11434 | +0.00101 | keep |
| a↔e | SG | +0.49628 | +0.00177 | +0.00324 | +0.15536 | +0.00089 | keep |
| Plain | SG | +0.02924 | — | +0.00157 | +0.00581 | -0.00492 | keep |
| Shakespeare | SG | -0.00003 | — | +0.00001 | +0.00019 | — | release |
| i↔o | GS | +0.23234 | — | +0.00438 | +0.04661 | +0.00113 | keep |
| a↔e | GS | +0.39969 | +0.00400 | +0.00647 | +0.12172 | +0.00095 | keep |
| Plain | GS | +0.02004 | — | +0.02004 | +0.01726 | +0.00000 | replace |
| Shakespeare | GS | +0.00971 | — | +0.01043 | +0.00929 | — | release |

¹ These columns use the fork at 16. Actions occurred 128 updates after the fork. A dash in Alarm means both alarm policies shared throughout. When triggered, both alarm policies kept the parent.

Only the early schedule in GS met every deployment criterion. The alarm fired at excerpt six on a/e in both orders and stayed silent on i/o for all
512 excerpts. Early scheduled forks protected both, at a new cost of 0.00089–0.00113.
Moving the fork 64 excerpts later left 0.04661–0.15536 of old damage. The saved parents
alone already showed 0.04336–0.15467 of worst drift on the four probes by that later fork.
A better decision about an already damaged snapshot cannot recover the earlier weights.

Even on plain SG stories, saving the early parent reduced worst old cost from 0.02924
to 0.00157. Sharing already met the limit. The extra capacity failed our economy rule,
although it improved those long-probe scores.

## Which signals separated useful backups?

At each clock, compare the same three predictors with either sibling removed. Transfer
its forecast mass to the surviving sibling and use the two-way router. The **parent signal**
is the larger cost of removing the parent across the two generated sets. The **copy signal**
is the cost of removing the copy over the last 16 incoming excerpts on the original pre-update
predictions, carrying the prior from the start of that window. Positive means the model helped.

1. If the copy signal is at most 0.03, release the copy and let the parent learn again.
2. Otherwise keep both if the parent signal exceeds 0.03.
3. Otherwise replace the parent with its copy.

Only the 128-update decisions changed subsequent training. All earlier choices are estimates
on common trajectories. For each actual fork, call a backup useful on return when removing it
raises the loss of the 128 returning targets by more than 0.03 on the path that retains both.
This is a different question from whether the backup was made early enough to preserve a skill.

Each cell shows **useful backups identified / backups flagged without a measured return benefit above 0.03**.
Fixed slots substitutes the surviving sibling’s predictions for the removed slot while leaving
the transition probabilities unchanged. The stricter rule raises only the parent threshold.

| Updates after fork | Generated alone | Planned keep | Fixed slots | Stricter exam | Copy signal alone |
|---:|---:|---:|---:|---:|---:|
| 16 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 7 / 0 |
| 32 | 4 / 0 | 4 / 0 | 3 / 0 | 0 / 0 | 10 / 0 |
| 64 | 9 / 1 | 9 / 0 | 9 / 0 | 1 / 0 | 10 / 0 |
| 128 | 10 / 2 | 10 / 2 | 10 / 1 | 5 / 0 | 10 / 3 |

Ten positive cases came from four spelling conflicts and eight negatives from four controls.
The first forecast clock missed every useful backup. At 64 the planned rule missed the late
i/o backup in GS. At 128 it kept two extra backups on ordinary SG stories, one per phase.
Raising the parent threshold to 0.15 lost half the positives at 128. Holding three slots
fixed and substituting the surviving sibling changed two of 72 decisions, GS early a/e
at 32 and SG late plain H at 128. [Task 83](../tasks/00083-return-access.md) explains the
router effect. The two alarm policies behaved identically throughout.

**A cheaper retrospective signal did as well or better.** At 32 and 64 updates, asking
whether the copy helped incoming predictions by more than 0.03 separated all ten positive
and eight negative return cases. This comparison was added after seeing the first results.
We did not deploy it. In particular, it still needs a backup before the damage occurs.
Both spelling changes had substantial incoming gains and the controls had small ones.
A useful new skill that does little harm could break that association.

A decision to drop a copy is a separate gamble. By the final window of 16 excerpts, removing
the copy cost more than 0.03 on all 18 retained paths. At 16, 32, 64 and 128 updates the
incoming criterion identified 7, 10, 10 and 13 of these respectively. There are no final
negatives for that question. For example, releasing a copy can discard recent improvements
even when a third permanent slot is unnecessary. The surviving learner can still adapt.

## What can be inferred about access?

Removing the parent at the first real return cost 0.12204–0.51580 bits per character across
the ten spelling-change forks. For the four early scheduled forks the gains were 0.28446
and 0.18922 on i/o, and 0.51580 and 0.25787 on a/e (SG then GS). These are matched
ablations at the return, measured separately from the effects of training decisions.
The router initially gave these four parents only 0.20–1.13% of the vote.

In the [access diagnostic](../tasks/00083-return-access.md) a parent qualifies if it beats
the system without it by more than 0.03. All ten qualifying backups also improved the deployed
mixture by more than 0.03. No eligible parent met the limited-access flag. The mixture still
paid for finding the right model. For example, in SG after early i/o the mixture was 0.04417
worse than using the parent alone. Absence of the flag does not imply instantaneous access.

There is only one distinct returning passage. The 18 forks reuse eight continuation paths, one
seed and two paired orders. The same return supplies the label for every clock on a given path.
The Shakespeare control tests damage to the returning story skill. It has no subsequent Shakespeare
return. A quiet result on that passage says little about whether a Shakespeare specialist would
help on Shakespeare. Use the four old probes for broader evidence.

## Cost and checks

A live backup adds 562,176 stored weights plus optimizer state and one extra forecast per
target, a 50% increase over the pair. A single examination generates 16,384 targets at the
fork and evaluating one clock scores 49,152 model-target pairs. All four checks cost 196,608
such scores, on top of generation and streaming work. A one-clock implementation can skip
three evaluations. The open probes, trajectory checks and audit are additional research costs.

The [CPU audit](../dev/verify_early_branch.py) independently reconstructed the filters from
saved target losses, alarm timing, forecast weights, ablations, decisions and first-return
scores. It checked the optimizer counts and hashes, frozen forecasts, generated prefix alignment,
the real inputs and SG condition for the GS check. It does not independently train the models.
The [score tables](../dev/early_branch_scores.py) include all four clocks and diagnostic baselines.
The 20 relevant unit tests and seven topic CUDA suites passed. A browser check at 320, 768 and
1,260 pixels verified all 18 panels, all 72 displayed actions and all three return traces per panel.
The eight continuations with all their comparison arms took 410 seconds, excluding data setup,
the two recovery runs and the independent audit.

From this directory run `make test recover run verify scores page OUT=/tmp/F96-copy` on an
empty path with the topic environment and F64 archive available. The default CUDA device is
GPU 0 in PCI order. The run also recovers GS if the SG condition in the plan is met.
For the recorded run we used a checksum-verified local copy of F64 and copied the results
to the data folder. Reproduction reconstructs the learner states from the original checkpoints.
The saved traces and hashes support score verification without another training run.

## Next

Test the incoming-only comparison prospectively at 32 updates against the generated test,
a cheap stored checkpoint and continued sharing. Keep a rolling checkpoint from before the
change, vary the change time independently of the save interval, and include several fresh
first returns per skill. Check whether early release sacrifices later learning. Charge for
the checkpoint memory and extra forecasts. The present evidence does not justify enlarging
the bank or claiming autonomous protection on unfamiliar conflicts.
