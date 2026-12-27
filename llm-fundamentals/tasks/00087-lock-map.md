# 00087 · Can a learned spelling change be fixed in place?

**27 December 2026 · Plan for [F99](../00099-lock-map/README.md)**

[F97](../00097-branch-size/README.md) found the correct i/o exchange in the largest
coefficients of its continuous map at 128 and 512, after identity at 64. At 512 a supplied
exchange still trailed the full copy by 0.03170 bits per character in GS. Decide whether to
freeze a learned translation once it stabilizes, then spend a few more weights on ordinary
story adaptation. A cheaper explanation for any benefit is simply removing the continuous
map's errors. Compare the same lock with and without the extra learning.

## Fixed comparison

Use [F64](../00064-local-split/README.md)'s final Winner pair, seed 2701 in both SG and GS.
Supply the fork, the story specialist (Live in SG, Saved in GS) and all incoming training
assignments as in F97. Freeze both originals and their optimizer states throughout. Use 512
fresh GPT-3.5 story excerpts H, another 512 for the open test and 32 GPT-4 excerpts G as
alternative first returns. Take one 129-character window at a seeded random offset per
eligible story, in file order, from TinyStories data03 rows [35000,40000), [40000,45000)
and [45000,50000) respectively. Use NumPy default_rng seeds 2919, 2920 and 2921. Check
128-character separation from earlier training and probes, and between splits. Use plain
H, i/o and the new r/s exchange, applied to input and target in both H splits. Keep G
unchanged. No return, test, source or spelling labels inform any update or decision.
Keep the closed exam sealed.

- **Frozen** duplicates the specialist for routing. **Exact** supplies the correct 27-row
  permutation throughout, for evaluation only. Check every Exact H target against plain
  Frozen within 0.0001 bits. Retain all 256 logits and tie both embedding uses.
- **Continuous** learns F97's 27 × 27 map. **Full** updates all parameters. As in F97 try
  0.01 and 0.03 for the map, 0.0001 and 0.0003 for Full. Use fresh AdamW with unit clipping,
  choose by lower cumulative pre-update loss through 128, break ties to the lower rate.
  Continue the winner. Early readings and cumulative means describe that selected path
  retrospectively. Charge for the second trial.
- **Lock** shares Continuous until update 160. Take the largest entry per row after updates
  128, 144 and 160. Lock only if these give the same permutation on all three readings.
  Guard against premature identity by waiting through the F97 discovery window and
  declining identity if Continuous beats Frozen by more than 0.03 on excerpts 97–160.
  No second attempt. If accepted, replace each row with its one-hot choice and freeze it
  before excerpt 161. If declined, stay on Continuous and count a missed lock.
- **Lock + vectors** uses exactly that decision. On acceptance, adapt only biases and
  normalization vectors for the remaining 352 updates. Use fresh AdamW at 0.003 with
  unit clipping, the selected vector rate on all F97 streams. Otherwise stay on Continuous.
  Matching the suffix across all three spellings lets plain H isolate domain adaptation.

## Decisions and limits

At 16, 32, 64, 128, 160, 256 and 512 report assigned mean cumulative pre-update loss
and held-out H in bits per character, lower is better. Score the post-decision state at 160.
Also score the first two frozen learners and the branch with F97's three-slot causal filter
(¼, ½, ¼ initially, 1/256 switch chance per target). Restart on open probes. At 512 start
each of the 32 first G returns separately from the same end-of-H prior for that arm. No
practice or chaining. Report the mean routed cost over Frozen and how many individual
128-target returns cost more than 0.03 extra. Give brief-return results separately from
the four old open probes, whose long-run cost was bounded in F97.

1. Count abstentions and incorrect locks. Require exact agreement on all six cases and,
   for both exchanges in both orders, at least 0.03 less held-out loss for Lock than
   Continuous at 512 to recommend projection for spelling.
2. At 512 measure Lock minus Lock + vectors on held-out H. Require improvement above 0.03
   on plain H in both orders and the same gains within 0.001 on correctly locked swaps
   to call this a material separate domain benefit. Incorrect or missing locks leave that
   decomposition inconclusive on the affected cases.
3. Apply F97's capacity rule to each case. Require Full to beat Frozen on held-out H by
   more than 0.03 and stay within 0.03 of Frozen on all old routed probes, else inconclusive.
   A learned branch qualifies if at most 0.03 worse than Full on both acquisition measures
   and at most 0.03 worse than Frozen on each old routed probe. Require the same branch to
   pass in both orders to recommend it for a spelling. Choose the smallest final private
   storage among qualifying options. Flag a separate access concern if mean first-return
   cost over Frozen exceeds 0.03. Do not infer learned assignment or immediate access
   from a capacity pass.

Record private tensor and optimizer bytes, costs before and after locking, extra forecasts,
trial updates and synchronized time. Keep per-target traces and private snapshots for an
independent scoring implementation. Stop on overlap, nonfinite scores, changed protected
state, failed inverse or audit checks. End after these six paired cases. They share stories
and one training seed.
