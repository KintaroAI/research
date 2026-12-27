# 00074 · Does the same alarm catch smaller spelling conflicts?

**2026-12-27** · [F00087](../00087-smaller-shifts/README.md)

The [F00081 alarm](../dev/branch_gate.py) recognized exchanged a and e
after six excerpts in both orders. It stayed quiet on ordinary stories.
Those two outcomes informed its design. Does a sustained increase in
prediction error still indicate damage on earlier skills under other
individual letter exchanges?

## Change only the spelling

Start every condition from the exact final [F00064](../00064-local-split/README.md)
Winner pair, after 32 return visits. SG learned Shakespeare then GPT-4
TinyStories, GS learned them in reverse. Resume both models, optimizers
and clocks separately for every order and condition. Use the first 512
excerpts of [F00068](../00068-third-text/README.md)'s GPT-3.5 TinyStories H,
seed 2701 with permutation 2703. Each excerpt has one context character and
128 targets. Use the archived F00068 Winner traces and scores at 512
for ordinary H, with no additional training on this condition.

Apply exactly one reversible lowercase exchange at a time, in this
fixed order. Exchange both inputs and targets, including the context
character, and apply the same exchange to the new H test. Keep all
four earlier open tests unchanged. Count affected training targets
per exchange over the 65,536 presented targets. The exchange names
do not imply a measured ordering of difficulty.

1. **ae** repeats [F00074](../00074-swapped-vowels/README.md) as the
   exact positive control in both orders. Require the same input order,
   pre-update scores, update recipients, optimizer clocks and state,
   parameters and open scores at 512. Both alarms must confirm at six
   and ordinary H must stay quiet. Stop on a mismatch before the other
   exchanges.
2. **io, nt, bp, mw, ck, qz** are the six stress cases, each from the
   same original checkpoints. Never carry a learner or alarm between
   cases. Test all six in both orders regardless of earlier scores.

Use the unchanged [two-learner Winner training](../dev/third_text.py)
from F00074. Both predict before each update. Only the branch with
lower completed excerpt loss learns, at the original 0.0001 rate.
Keep the original causal forecast mixture. End every trained arm at
512 updates. No third learner, replay, branch copy, alarm intervention,
new learning rule, task ID or indication of spelling change. Use open
passages only. Keep the closed exam sealed.

## A passive alarm

Use F00081's exact Gate. Feed it the smaller of the two mean pre-update
losses in bits per character for each of the 8,176 paired F00064
excerpts, including all returns. Confirm silence. Continue directly
with the 512 new readings for that condition without a reset or
boundary flag. The alarm has no access to text, targets, labels or probe
scores. A reading is available only after the excerpt completes.

Compare the latest four readings with the immediately preceding 128
disjoint readings. A high window has a recent mean strictly above the
reference mean plus the larger of 0.10 and three population standard
deviations. Reset the streak on any tie or lower result. Latch the
first fourth consecutive high window. The overlapping windows are
correlated. Damage at 512 cannot affect the detector or training.

## Decisions

Report first confirmation in new excerpts as **early** at rows 1–16,
**late** at 17–512 or **silent** throughout. Also report the longest
streak, peak excess, per-branch update counts, online loss and gain
on the matched new test. The alarm has no effect on these outcomes.

For each earlier test, measure the pair's routed cost at 512 minus
its cost before the continuation. Use the largest of the four increases
as damage. Report which old test incurred it. Score two separate
comparisons with strict cutoffs of **0.03** and **0.15** bits per
character, the earlier retention and stop thresholds.

* For damage above a cutoff, early is a hit, late is a delayed warning
  that missed the deadline, and silent is a miss.
* At or below that cutoff any warning is a false alarm, separating
  early and late ones. Silence is correct.
* For each cutoff, call the alarm reliable on these stress cases only
  if all damaged cases are early and every other case is silent.
  Require both damaged and undamaged examples to judge discrimination.
  Report both orders and keep the two known control spellings separate
  from the 12 stress trajectories. No tuning or additional runs.

These are repeated permutations of the same material and paired models
with one initialization. This measures association with damage at a
single endpoint. It cannot tell when the damage began or what opening
a new slot would have accomplished.

## Verification

Check input order, reversal, changed-character counts, passage separation
and archived parent hashes. Verify clock continuity, exact control
parity and the integrity of Winner decisions. Stop on nonfinite results
or a verification mismatch. Independently recompute the alarm from the
recorded scores, all four damage values, categories and both verdicts.
Repeat trained trajectories from the original checkpoints and compare
scores, selections, weights and optimizer states. Archive traces,
checkpoints, checksums and a self-contained interactive viewer in
`~/data/research/llm-fundamentals/exp_00087/`.
