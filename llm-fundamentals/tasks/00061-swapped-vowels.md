# 00061 · How much spelling conflict can the pair absorb?

**2026-12-27** · [F00074](../00074-swapped-vowels/README.md)

In [F00068](../00068-third-text/README.md), two learners handled three
sources. Even the frozen pair predicted nearly every new story excerpt
better with the existing story learner. Ordinary GPT-3.5 and GPT-4
TinyStories might count as the same skill. Keep the stories and change
the compatibility of the writing system.

## One change

Apply a fixed swap of lowercase **a and e** throughout the third
source, including its input letters and test passage. All other symbols
are unchanged. Both are common letters and the change is reversible.
For example, "a little bear" becomes "e littla baer". This is a
controlled artificial conflict. It does not make the texts independent.

Otherwise repeat [F00068's protocol](00055-third-text.md). Start with
the exact same final F00064 SG and GS Winner pairs, rates, optimizer
clocks, forecasts and open S and G tests. Keep H's order, one pass
through 6,144 excerpts, one update at most per excerpt and no replay.
Use F00068's identical Frozen, Random and Winner code. No supplied
identity or translation at prediction time. Check the reversal, raw
target counts and disjoint held-out passages at 128 characters. No
new training data or third slot.

Use the existing gate. Stop a learning arm on any earlier skill damage
over 0.15 or new cost over 0.15 versus Frozen at 512 or 2,048 updates.
For Winner require at 6,144 an improvement of at least 0.03 on the new
test and at most 0.03 loss on each old test, in both orders. Report
which branch received the updates, performance at common checkpoints,
and individual costs on old skills. Compare to ordinary H at matching
checkpoints. The new test is harder to start with, so more gain alone
cannot establish success.

If the pair fails, identify which learner and test lost ground before
spending extra memory. Verify all six trajectories, states, scores and
update sequences on a full repeat and compare the shared inputs,
probes, model state and clocks to the original run.
