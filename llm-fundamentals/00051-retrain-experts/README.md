# F00051 · Retrain the experts

**Complete · 2026-12-27** · [Plan](../tasks/00038-retrain-experts.md) · [Implementation](../dev/retrain_experts.py) · [Makefile](Makefile)

**The second seed reproduced both the win and the limitation.** Competitive
learning beat random updates, freezing and the single model pretrained in
long blocks in both directions. An alternate curriculum available to a single
model from the start again won on Shakespeare in the S-first comparison.
That cost exceeded the 0.03 guard.

[Compare 32 visits](/home/user/data/research/llm-fundamentals/exp_00051/comparison.html) · [Results](/home/user/data/research/llm-fundamentals/exp_00051/summary.json)

## Independent training

Repeat [F00041](../00041-small-steps/README.md) and the controls from
[F00043](../00043-one-or-two/README.md). Reinitialize the Transformer
with seed 2751. Permute training batches, disjoint online excerpts and the
random comparison independently of those earlier tests. Reuse the same
normalized Shakespeare (S) and GPT-4 TinyStories (G) texts and open probes.
This checks training variation on the same data.

Each blocked learner sees 2,048 updates from one source, then 2,048 from the
other. Each update has 16 excerpts with 128 targets each. The adjusted
alarm triggered on the third new batch in SG and the first in GS. Save the
moving parameter average including that update. Pretraining continues on
Live for the remainder of the second block. Joint sees identical per-source
batches in alternation, starting with S. The three initializations match.

During 32 return visits, each update uses just 128 targets. A causal mixture
combines the two branches using earlier errors. **Frozen** stops learning,
**Random** assigns updates using a balanced shuffled tape, **Winner** updates
whichever branch predicted the completed excerpt better. **Blocked** uses
only the live branch from long-block pretraining. **Joint** uses the single
alternating checkpoint. All trainable learners peak at 0.0001. The saved
average has a new optimizer and warm-up. Others retain AdamW state.

## Prediction before learning

Lower bits per byte are better. The early column averages the first eight
excerpts of all visits. No learner stopped at the 512-excerpt check.

| Order | Method | S | G | Early | Overall |
|---|---|---:|---:|---:|---:|
| SG | Frozen | 2.32883 | 1.57924 | 1.96466 | 1.95404 |
| SG | Random | 2.23216 | 1.58035 | 1.93799 | 1.90625 |
| SG | Winner | 2.15243 | 1.50642 | 1.84638 | 1.82943 |
| SG | Blocked | 2.41218 | 1.56939 | 2.07919 | 1.99079 |
| SG | Joint | 2.08800 | 1.65787 | 1.93286 | 1.87294 |
| GS | Frozen | 2.26744 | 1.66193 | 1.97670 | 1.96468 |
| GS | Random | 2.09561 | 1.73908 | 1.96270 | 1.91734 |
| GS | Winner | 1.99116 | 1.66589 | 1.84945 | 1.82852 |
| GS | Blocked | 2.05999 | 1.98631 | 2.09146 | 2.02315 |
| GS | Joint | 2.08875 | 1.65694 | 1.93422 | 1.87284 |

Winner saved 0.07683 and 0.08882 versus Random, clearing 0.03 both times.
Against Frozen it saved 0.12461 and 0.13616. The worst increase across
the four final probes was 0.02243 on GS stories. Both orders passed the
0.03 guard. Winner also saved 0.16136 and 0.19463 over Blocked and cleared
the individual text and test guards.

Against Joint, Winner saved 0.04351 and 0.04432 overall. On SG it cost
0.06443 on Shakespeare. The first seed cost 0.06189 there. The lead
on stories was large enough to hide that problem in the overall score.
On GS the largest individual penalty was 0.00896, so GS passed.

## Separate skills

| Order | Final test | Live | Saved | Pair |
|---|---|---:|---:|---:|
| SG | old-S | 3.25479 | 2.53078 | 2.51326 |
| SG | old-G | 1.54355 | 2.61771 | 1.54351 |
| SG | end-S | 3.22930 | 2.46504 | 2.45538 |
| SG | end-G | 1.44826 | 2.62907 | 1.44976 |
| GS | old-S | 2.39376 | 3.24584 | 2.39150 |
| GS | old-G | 2.44850 | 1.71168 | 1.69909 |
| GS | end-S | 2.33228 | 3.21157 | 2.33134 |
| GS | end-G | 2.44429 | 1.61710 | 1.61046 |

Old and end are the earlier and later held-out passages. Winner assigned
1,022 updates to Saved in SG and 1,013 in GS. In just 2 and 11 of 2,048
excerpts the winning learner differed from the expected specialization.
Both predictors ran on every character. Inference requires two forward
passes, two models and a scalar mixture state. A single learner uses half
the parameter storage and one forward pass.

These specialists had both learned their texts by the first return visit.
[F00045](../00045-recruit-on-surprise/README.md) tests how much of the
benefit survives when competition starts at the alarm instead.

## Reproduction

Run `make test run verify page OUT=/tmp/retrain51`. All 24 tests passed.
The full GPU rerun reinitializes all three starting models and repeats
all 12,288 pretraining updates and 16,384 online updates. The checks include
independent alarm timing, starting probes, assignments, all recorded costs,
model tensors, optimizer states and clocks. No third seed or tuning.
