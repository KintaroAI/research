# F00136 · Can an idle reader help when Shakespeare returns?

**Plan · 28 December 2026** · [Report](../00136-wake-style/README.md)

[F132](../00132-first-gradual/README.md) learned a gradual
Shakespeare mixture. Its second reader won only eight and
eleven of the last 4,124 story updates. Can we still use its
knowledge for a rare passage while saving predictions within
each passage? A simpler explanation would be that the first
32 targets already identify the right reader.

## One frozen comparison

Read only the final Twice open losses from F132, seeds 2702
and 2703. Each file has 506 stories followed by 506 Shakespeare
passages, 128 target losses in nats per reader per passage.
The F132 aggregate scores and update counts are known. This
is a new decision on old data. No training, fitting, source
cues, updates between probes, closed exam or latency claim.
Reset every passage. Labels are for evaluation only.

- **Always** uses the F132 mixture. Run both readers on the
  prefix of 32. Start the scored suffix with equal shares.
  After each target multiply the weights by the probabilities
  assigned to that observation and renormalize.
- **Agree** uses [F116](../00116-prefix-agreement/README.md)
  unchanged. Choose the winner of the prefix by total loss.
  Mix until that same reader leads by at least eight bits of
  cumulative suffix evidence. A lead for its rival does not
  qualify. Both predict the crossing target. Only the winner
  predicts later targets. Count a release only if work remains.
- **Prefix** chooses immediately after 32 and never mixes.
  **Clock** mixes for the first 22 suffix targets and commits
  to their winner. This is a fixed work reference from F116's
  21–22 dual targets. Report the work difference. Call it
  matched only within two dual targets on average per seed.
  All ties favor the first reader.
- **Never** uses only the reader that won more of F132's
  last 4,124 story updates, the first in each seed. The
  second reader stays off even on the prefix.

## Decision

Require Agree to stay within +0.03 bits per character of
Always on the last 96 targets on **each style in each seed**.
Use the F132 margin. Require at least 15% fewer total target
forecasts on the equal-size probes in each seed, below F116's
roughly 24% saving. Each active reader pays the full 32
prefix targets and all suffix targets through release. Always
costs 256 per passage and Never 128. Others cost 160 plus
the dual suffix duration with cached state. Apply the same
gates to controls. If a simpler rule passes too, the test
cannot establish a need for agreement. If Never passes the
loss test, a sleeping reader has no demonstrated value here.

Report duration, reader kept, cases where the other reader
would have won the remaining targets, losses and costs by
style. Also show the arithmetic expectation for one Shakespeare
passage in 32, the first block density in F132. This illustrates
why pooled scores can conceal a rare failure. It is no new
sequence. Both readers still run at the start under Agree.
No conclusions about saving weights or selectively starting
a completely inactive model.

Use one CPU and NumPy. Pin both archives. Stop on changed
data, invalid losses, mismatch with published F132 mixture
scores, timing, work or independent scoring discrepancies,
or failed exact repeat using the reproduced F132 arrays.
