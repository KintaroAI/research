# 00023 · Which neighboring inputs deserve a connection?

**2026-12-27** · [Column 32](../00032-learned-neighbors/README.md) · [Decision](../../DECISIONS.md#separate-better-connections-from-safer-refusal)

Will a shortlist learned from agreement beyond a shared rhythm help
[Reserve](../00031-repeated-patches/README.md) when a perfect shortcut breaks?
[Sorter 33](../../thalamus-sorter/00033-discount-activity/README.md) could
refuse spurious links. Its entire prediction gain came from constant guesses.
Require a pair prediction on every visible case here.

## Stream and information

One population has eight independent bits conditional on the rhythm, eight
perfect copies and eight stronger reflections of that rhythm. Shuffle sender
identities. The eight receiver targets are AND of consecutive originals on a
ring. For the hidden control use a separate inaccessible ring under the same
rhythm. Every 16 scenes rates alternate between 1/4 and 3/4 for the originals,
1/32 and 31/32 for the stronger decoys. Run 128 observations for wiring,
256 more for acquisition, then 256 with copies independently redrawn at the
original rate while the rhythm persists. No switch message. Compare clean
feedback with six randomly placed flips per receiver in 640 steps, about
Column 31's 1%. Learners see their own reported correctness after prediction.
Score clean targets. Use seeds 3201 and 3202, second for replication. No tuning.

Freeze at the break and the end. Probe 256 fresh scenes per combination of
copies aligned or broken and rhythm present or absent (fair independent
sources without the rhythm). Match the underlying draws across combinations.
This includes the original distribution on return before any relearning.
No probe may update anything. These are open synthetic scenes.

## Intervention and controls

For 128 steps compete across all 276 pairs. Use those same reports to
rank each input by its association with the receiver within high and low
population activity, excluding that sender, an adaptation of Sorter 33.
Score by the sum over strata of absolute covariance weighted by sample
count. Keep six senders and let all 15 pairs compete thereafter. Preserve
ballots of surviving pairs. The six are fixed after step 128.

- **Raw** uses one stratum. This measures what correcting for rhythm adds.
- **Fixed** preassigns six random senders per receiver.
- **Shuffled** permutes the learned lists across receivers, preserving
  every in-degree and out-degree.
- **Open** keeps all pairs competing. No restriction based on activity.

Use Column 31's local lifetime votes, conflict reserve and priority.
The leader predicts and the least observed other pair challenges. Keep a
demotion in place of permanent retirement so all learners can always send
two messages. A tied or unobserved patch answers zero. Count those separately.
Report a diagnostic refusal if the leader would retire or the entry is tied.
Measure the majority fallback and mistakes it would save or introduce,
including refusals on visible data. Neither can change the primary score.

Match two pair checks and messages per receiver per update. Compute the
same rank options for the restricted interventions, conditioning only
access on the selected list. Compare to Open also with the rank pipeline
bypassed and its budget available for extra challengers during the first
128 steps (**Wide**). Allow one extra complete pair vote update per sender
statistic per step, including an extra allowance for ranking. This favors
competition under a fixed work ceiling. Report actual counts, the cost
model and CPU time. Do not infer wall time equivalence from message counts.

## Decision and stopping rule

On each seed and feedback dose require fewer clean mistakes over the 256
post-break updates across all visible receivers against Fixed, Shuffled,
Open and Wide. Require the same direction on fresh broken, fair inputs
after training. Require improvement on the post-break stream even when
restricting comparisons to decisions where both methods had strict patch
votes, to exclude a win from default answers alone. Credit the background
correction separately only if those comparisons also hold against Raw.
A tie misses the corresponding claim. Use strict improvements because
Column 31 Reserve could recover in only two steps, leaving little margin.
With no initial alias use or no true pairs retained on visible streams the
recovery mechanism is inconclusive. Report the number of affected receivers,
acquisition errors and time to stable selection of the correct table.
Run both seeds once under the same fixed plan. Stop on invariant failures,
including probe leakage, mismatched streams or unequal primary call counts.
Do not expand the search on failure.
