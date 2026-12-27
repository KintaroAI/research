# 00008 — Can earlier cues protect conflicting local rules?

**Date** 2026-12-27

## Context

[The local cell example](00007-neighbor-cells.md) saw each neighboring pair produce a
single answer. Now every pair has two incompatible answers. Can earlier activity guide
a learner to the right local table before it sees the result?

## Method

- A world shows an opening strip of eight single-tile cues, then an input row and finally
  its consequence. Two distinct cue tiles occur among six identical neutral tiles.
  Both endpoints are neutral. A before B signals XOR and B before A signals XNOR.
  The learner receives textures only. It knows the boundary between opening and row.
- Teach five episodes of the first rule, then five of the other, with no replay. Repeat
  from scratch in the opposite curriculum order. The two cues are adjacent in training,
  once at every interior placement in ascending order. Each input row is 00110 in
  textures, so all four input pairs occur exactly once. No rule labels enter the learner.
- A shared table overwrites older associations. Three models have room for two tables.
  The first observation recruits one table. Once a result arrives, a mismatch with every
  table recruits a spare if available. Train the table that matches the result and its
  running mean of the opening features. Routing before the result uses the closest mean,
  breaking ties in favor of the earliest branch. Compare cue counts, immediately
  successive ordered pairs, and ordered pairs accumulated over the whole opening from
  a running count of past activations. The last is a trace that resets at each opening.
- Freeze at the end of the first block and after each new lesson. Cross every eight-tile
  binary input row with every placement of the two cues inside openings of length 8
  and 16, in both orders. Group seen timings, unseen gaps, and longer openings. Score
  old, new and both consequences exactly on the same input. Check history swaps,
  old tables in isolation and whether later lessons changed their associations.
- Also test whether dynamic programming restores the input given the true consequence
  and its first tile after selecting a table. Expose whether choosing the wrong route
  can still yield a uniquely consistent but wrong reconstruction.

## Stop and decision

Use one deterministic exhaustive check. Stop on a failed oracle, information leak or
unexpected mutation of an inactive table. No tuning or second training budget.
The trace passes if every old and new answer is correct together on unseen gaps and
longer openings after five new lessons in both curricula. If a cheaper feature
matches it there, prefer the cheaper feature. Report the earliest acquisition
and any temporary loss separately. A pass demonstrates a sufficient mechanism in
this world with known boundaries and perfect observations.
