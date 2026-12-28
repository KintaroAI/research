# F00138 · Can we call a reader late and release one early?

**Plan · 28 December 2026** · [Report](../00138-invite-release/README.md)

[F137](../00137-rouse/README.md) saved about 22% of forecast
work by inviting a reader selectively. [F136](../00136-wake-style/README.md)
saved about 30% by deciding when to stop using both readers
on a different pair of histories. Their errors might compound.
Test the combination, with no fitting or tuning. Earlier
results and the F135 aggregate losses are known.

## Frozen replay

Use all twelve [F135](../00135-live-arrivals/README.md)
final Twice pairs on the shared open probes, 506 stories and
506 Shakespeare passages per trial. Reset every passage. Use
neither source labels nor other test passages for decisions.
Score bits per character on the last 96 targets. Charge the
entire 32-target prefix to each reader used.

- **Always** runs both, mixing from equal weights at the
  start of the suffix. Multiply each weight by the probability
  of each observed target and renormalize for the next one.
- **Rouse** starts the reader that won more of the final 1,024
  training updates. Invite the other only if this prefix loss
  exceeds the mean plus one sample standard deviation of the
  busy reader's 1,024 pre-update prefix losses. When
  invited, run it through the whole prefix and mix as Always.
- **Agree** starts both. Mix until the reader better on the
  prefix leads by eight bits or more on the suffix alone.
  Both predict the crossing target. Keep only that reader for
  the rest. **Prefix** starts both and immediately commits to
  the prefix winner. Break all ties in favor of reader zero.
- **Rouse + Agree** and **Rouse + Prefix** make exactly the
  Rouse invitation, then use Agree or Prefix only if invited.
  Any uninvited passage uses the busy reader alone throughout.

## Judgment

Require Rouse + Agree to stay within +0.03 bits per character
of Always on **each style in every trial**, and save at least
35% on the balanced probes in **each trial**. This raises
the work target above the typical saving from either rule.
A simple prefix choice already saved 37.5% in F136. Apply
the same tests to every arm. If the cheaper combination passes,
agreement is unnecessary at these margins. Report every failure
and partition losses into skipping and early release by
comparison with Rouse. Charge 128 forecasts when no invitation
is made and 160 plus the number of shared suffix targets
otherwise, assuming cached state.

Replay only. No timing or storage claim, closed exam,
learning or new texts. These histories share two starting
models and the open passages. Check the invitation against
F137, independently reconstruct scores and costs from raw
losses, and repeat on separately reproduced F135 arrays.
Stop as inconclusive for changed inputs, missing predictions,
nonfinite scores, failed checks or a differing repeat.
