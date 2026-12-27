# F00082 · Which learner should a new branch copy?

**Complete · Both orders passed on the development cases · 2026-12-27** · [Plan](../tasks/00069-copy-window.md) · [Chooser and audit](../dev/copy_window.py) · [Training](../dev/third_branch.py) · [Makefile](Makefile)

**The new copy went from eight updates to 498 out of 512.** Choosing
a parent by its last four excerpts instead of just the last one fixed
the failure in [F00081](../00081-third-branch/README.md). The system
kept the original stories while the copy learned a competing spelling.

[See the six decisions leading up to the split](/home/user/data/research/llm-fundamentals/exp_00082/comparison.html) · [Full results](/home/user/data/research/llm-fundamentals/exp_00082/summary.json) · [Control checks](/home/user/data/research/llm-fundamentals/exp_00082/audit.json)

## A different parent

S is Shakespeare and G is GPT-4 TinyStories. Start with F00064's
two Transformers already trained in order SG or GS. Their labels
Live and Saved refer to how each began. The new stories, X, come
from GPT-3.5 TinyStories with every a and e exchanged, including in
the separate test. All costs below are bits per character.

In each order the alarm still waited for four consecutive high readings
of recent prediction error. It fired after six X excerpts, each with
128 targets. Copy the learner with lower total pre-update loss on
excerpts 3–6. Its weights and optimizer are copied after update six.
No change to the forecast mixture, tie priority for the copy, learning
rate of 0.0001 or rule that only the best predictor on each excerpt
updates. No source cues or training replay.

| Earlier order | Story specialist | Winner on sixth | Winner on four | Average margin |
| --- | --- | --- | --- | ---: |
| SG | Live | Saved | Live | 0.03473 |
| GS | Saved | Saved | Saved | 0.12327 |

The margin is the winner's advantage over the other learner averaged
over four excerpts. We knew from F00081 that this change would select
the story specialist twice. Whether the copy could then compete was
still open.

## Where learning went

| Order | Excerpts | Live | Saved | Copy | Worst old cost | Gain on X | Online loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SG | 512 | 3 | 11 | 498 | 0.00177 | 1.37383 | 2.47529 |
| SG | 2,048 | 3 | 11 | 2,034 | 0.00169 | 1.57450 | 2.15065 |
| SG | 6,144 | 3 | 11 | 6,130 | 0.00137 | 1.68958 | 1.99410 |
| GS | 512 | 2 | 5 | 505 | 0.00400 | 1.41712 | 2.42432 |
| GS | 2,048 | 2 | 5 | 2,041 | 0.00409 | 1.61667 | 2.09813 |
| GS | 6,144 | 2 | 5 | 6,137 | 0.00395 | 1.71065 | 1.95302 |

Old cost is the largest increase on the original and later probes
for G and S against the starting pair. Gain is the drop in X loss
against that same pair. At 512 the extra cost on X versus two
learners in F00074 was 0.00089 and 0.00095. Online losses rose
0.00163 and 0.00118. The original SG failure cost 0.50387 on the
older tests at that point.

At 6,144 the SG copy scored 1.88190 on X and 3.33370 on original G.
Its parent scored 3.70147 and 2.02482. In GS the copy scored 1.85425
and 3.46939, its parent 3.59086 and 2.01463. **The copy itself lost
the original spelling.** Keeping the parent and routing predictions
protected the deployed system. It takes three predictions per target
and 1,686,528 parameters, up 50% on both counts.

## Scope and checks

Run `make test run verify page` with the prior archives. All 24 tests
passed. The comparison checks first choices against F00074 and F00081
losses, timing, unmodified pre-copy probes and the entire GS control,
including its final weights and optimizer. Full repeats compared all
forecasts, update choices, scores and states. The only training change
from F00081 was parent selection. The X test uses one artificial swap
and both pairs share one model seed. The window was chosen after seeing
a failure. Test a different pair and order of excerpts before relying
on it. The capacity cost and the behavior on weaker conflicts remain
open.
