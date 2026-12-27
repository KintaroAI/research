# 00068 · Open a third branch only when the pair stays surprised

**2026-12-27** · [F00081](../00081-third-branch/README.md)

[F00074](../00074-swapped-vowels/README.md) sent almost every update
on the new spelling X to the story learner, which then lost ground on
old stories. Ordinary H transferred well in [F00068](../00068-third-text/README.md).
Both were GPT-3.5 TinyStories. X had a and e exchanged.

In F00080's first traces both clocks fired for one excerpt during
a familiar return. An independent exploratory check also saw isolated
crossings in the F00067 and F00072 histories. Reuse these **development**
streams, including those two checks, openly. No claim of independent
confirmation. Keep only the 128-row clock and require a full recent
window's worth of consecutive evidence. Test the consequences of
real growth only if this warning passes first.

## Screen before training

After each excerpt of 128 targets, observe the smaller of the two
pre-update mean losses. Compare the latest four readings with the
128 immediately preceding them as in [F00080](../00080-pair-alarm/README.md).
A high reading means the four-row mean is above the reference mean
plus the larger of 0.1 bits per character or three population standard
deviations. Require **four consecutive high readings**. The windows
overlap. The fourth confirmation becomes actionable after its update.

Run from the first paired prediction of each Winner pair. Require
silence through all the initial paired updates and return visits in
F00064, F00067 and F00072. Require continued silence across all 6,144
additional H excerpts from F00068 and a first alarm on the alternative
X within 16 excerpts, in each source order. No reset or source flags.
Stop the entire study if the screen fails. The model only sees its own
completed prediction errors. Archive and independently recompute the
screen. All gate data are available as recorded scalar traces.

## A single conditional fork

If qualified, use exactly F00074's X stream after F00064, both SG
and GS, resuming the identical model pair and optimizer clocks.
Initialize the error monitor from the observed history. Check every
update through confirmation against F00074. Do not retrain on any
earlier excerpt. The silent H path is already the exact F00068 run
and incurs no additional training.

At confirmation, clone the better predictor of the triggering excerpt
after its update. Copy all optimizer moments and clocks. Split its
forecast probability mass equally with the clone. Thereafter evaluate
all three predictors. Continue to let just the lowest-loss learner
update, breaking exact ties in favor of the new copy. Keep the 0.0001
learning rate. Preserve the causal mixture with 1/256 total switch
probability shared uniformly between other learners. Separate test
passages start with a uniform prior. No new signals or labels.
Count the persistent memory and forecast overhead of the new branch.

## Decision

Apply F00068's original gates in both orders. Stop an order at 512
or 2,048 for harm over 0.15 on any original test or new cost over
0.15 relative to the original frozen pair. At 6,144 require all four
old costs at most 0.03 and at least 0.03 gain on X. Also require
a competitive new skill, at most 0.03 extra X cost versus F00074's
two-branch Winner at the common 512 endpoint. Compare the online
losses at equal lengths, preserve per-model scores and report actual
update shares. If the learners meet the gates, test on a fresh start
before generalizing. If protection fails, determine whether loss
occurred before recruitment or after opening the new branch.

Repeat training from the original checkpoints to verify all forecasts,
errors, clocks, choices and parameters. Test mixture timing, clone
independence, forecast mass, two-way parity and lack of future
dependence. This experiment conditions growth on an error pattern
selected from known failures and uses a fixed cap of three learners.
