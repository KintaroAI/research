# 00069 · Which learner should a new branch copy?

**2026-12-27** · [F00082](../00082-copy-window/README.md)

At F00081's first 512-excerpt check both orders had detected the spelling
conflict at excerpt six. Both had copied Saved, the better predictor
on that one excerpt. In SG, Saved knew Shakespeare and the copy got
only eight updates. The original story learner lost the old spelling.
In GS, Saved knew stories, and its copy got 505 updates. The pair kept
the old skill at that checkpoint.

We inspected the preceding losses. The model better over the four
excerpts that produced the last signal would have picked the story
learner in both starting orders. The SG advantage there was only
0.0347 bits per character. This test asks whether the choice of parent
accounts for the failure. It uses known evidence to select its window
and cannot validate the rule on new examples.

## Single change

Repeat [F00081](00068-third-branch.md) after full verification. Choose
the parent with smaller **total loss over the four most recent
excerpts**. These are already observed for the alarm. Copy after the
triggering update, including the chosen learner's entire optimizer.
No other training intervention. The decision knows neither the letter
permutation nor the story learner's identity. Do not replay any part of
the stream. The probability split, tie resolution, chance of switching,
one update per excerpt, probe and stopping policies stay unchanged.

Check timing and all pre-fork loss traces against F00074 and F00081.
Require the same parent and bit-identical trajectory through the
last measured endpoint in GS, including model and optimizer states.
Verify SG's branch choice against its actual pre-update losses and
report how often the copy learns. The 512 comparison against F00074
must still be within 0.03 on X. Apply the same 0.15 early stops at
512 and 2,048. At 6,144 require at least 0.03 saving on the new test
and at most 0.03 cost on every older test, separately for both orders.
Repeat every changed training trajectory in full and audit the first
choices. A pass calls for an independently initialized confirmation.
