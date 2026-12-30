# F226 · Can a small full-prefix contribution preserve the local answer?

[F214 Bridge](../00214-bridge-long/README.md) · [F225 requested reads](../00225-bridge-retry/README.md)

Use only the verified F225 log probabilities. Bridge Base supplies
90% of the next-byte distribution and Last4 supplies **10%** at
each requested query. For each candidate's actual next byte,
convert its two log probabilities to one mixture probability.
Then sum the logs of these mixtures over the candidate. This
corresponds to mixing two normalized distributions at each step.
It differs from mixing logits or assigning one weight per name.

## Fixed comparison

Keep both F225 starts, both earlier spellings, both candidate
continuations, all 128 medium and 128 far stories and the same
explicit timing. A caller requests four predictions starting just
before the second name. Later letters are conditioned on the
candidate so far. Leave unused fourth entries at zero log cost.
Use the same Last4 share across all bytes, stories, gaps and seeds.
Show 0%, 1%, 10%, 50% and 100% with no tuning.

As a damaged control, repeat 10% with the **Last4** logs from
the opposite earlier spelling within that story. Preserve Base,
the candidate and the teacher-forced letter history. This control
requires counterfactual prompts. A difference can indicate use of
the earlier cue. It cannot isolate a specific key.

## Decision

For each start the 10% mixture must meet every condition below.

* Medium paired wins finish at most five below Base in aggregate.
* Far wins reach at least half the Last4 count, with a strictly
  positive lower 95% paired bound on the gain over Base.
* Mean cost in bits per complete matching far spelling is strictly
  lower than Base.

Separately test the full F225 goal by replacing the half-Last4
threshold with 80% of Dense. Report both decisions. A valid miss
on either start is negative for the corresponding goal. Missing
inputs or a failed check leave the comparison inconclusive.

Require both strict preferences to follow the earlier mention.
Report matching and competing costs separately, shared, gained and
lost wins and paired differences from Base. Use 5,000 shared
whole-story bootstrap draws per gap with seed 226. Recheck F225
provenance, schedules, padding and endpoints. Verify every mixture
by independent probability arithmetic, including a hand example.

No model execution, training or closed exam. These reused prompts
measure recovery at a supplied time. The logs cover the scored
letters only. Generalization to other text, confidence scales and
free generation is unknown. A deployed mixture would still need
the four full-prefix reads, stored raw K/V, and both outputs through
the final projection, feed-forward block, vocabulary readout and
normalization. No speed claim.
