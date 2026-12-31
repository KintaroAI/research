# F581 · Does evidence from a short suffix help a reader notice the return?

[F579](../00579-recsa-permute/README.md) found that the extra
four-bit requirement made few calls but gave up much of the
passage gain from the first words of a returning story.
Old evidence against short context can delay the first call.

## Causal early exceptions

Reproduce F579's complete panels, forecasts and F575 GuardCopy,
Original and Four policies. Keep original visible-history
permission for every lookup. Allow an extra call alongside
Four if evidence from a recently completed 32-token block
indicates a possible change. No fitting or new model passes.
Use no source labels, positions of returns or prospective IDs.

* **Suffix**, primary. Compare the last 32 prediction costs
  of Local512 and Local96. Let the alarm be the maximum over
  the 32 suffixes of the sum of Local512 cost minus Local96
  cost. Permit a call if that maximum reaches four bits. At
  step zero use the visible prices V512 and V96 from the first
  visible preceding block only. Use the already issued
  forecasts for all other blocks. Do not use any hidden future
  logit or a new reading.
* **Lower** uses two bits. **FullBlock** uses four bits on the
  whole block, to check the effect of the suffix search.
* **Match** requires at least one already observed ID in the
  last block costing at least eight bits to Local512, where
  F572's full lookup voted correctly and *all* tied continuations
  were more than 512 positions back. None at the first step.
  **Either** adds Match to Suffix. The votes were already needed
  for GuardCopy. Report all controls without adapting thresholds.
* **HalfBit** uses the same suffix maximum at half a bit as
  a sensitivity at higher spending.

Preserve all original Bayesian updates. When a passage is
denied, issue the exact no-call branch and feed back only that
forecast. Ignore the outcomes of skipped passage reads.

## Decisions

The primary criterion is F579's deployment decision plus a
positive lower bound for the increase in source-specific
savings relative to Four. Use the identical 5,000 paired
circular draws in blocks of 64 windows. Require .005 bits
over Never on Interrupted and .005 after subtracting the
change on Removed, each with positive lower endpoint.
As in F579 require 80% retention of Original after subtraction,
75% fewer lookups than Original on Intact, and .002 average
cost tolerance over Anchor there. Require nonnegative point
and lower endpoints for these margins. Point failure is
negative, bound-only failure inconclusive. Show the first
32-token savings, contact, harms, and full call budget too.
These are development probes reusing F579. No timing
improvement is implied. The closed exam stays sealed.

Check the archived model and price chain, F579 controls,
planted suffix and time decisions, unread passage perturbation
and threshold fixtures. Recompute in a fresh process and verify
with independently calculated decisions, joint probabilities
and estimates on CPU.
