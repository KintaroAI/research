# 00055 · Can two learners handle a third source?

**2026-12-27** · [F00068](../00068-third-text/README.md)

[F00064](../00064-local-split/README.md) formed distinct predictors for
Shakespeare (S) and GPT-4 TinyStories (G) in either order on its first
pass. Require full verification of F00064. Try the other TinyStories
source (H, GPT-3.5). This is unseen by those models and closely related
to G. F00034 observed transfer between G and H. If sharing is useful,
G's predictor should do most of the learning, with limited cost on G.
No third slot or source label is available.

## Comparison

Resume both final Winner pairs, including both optimizer states after
the 32 return visits. Preserve both clocks, the 0.0001 rate and the
causal mixture. Start the forecast prior at equal odds on resumption
and at each open test, independently for each arm. Give each arm the
same 6,144 shuffled 128-target excerpts of F00033 H once, using the
next shuffle seed after S and G. Keep all four S and G probes. Add
F00033's open H probe. Check disjoint 128-byte spans with training and
the returns using the existing corpus checks. Use no replay.

- **Frozen** scores every observation without updating either learner.
- **Random** gives one learner the update after each forecast. Choose
  using a fixed balanced permutation, independently of errors.
- **Winner** gives the better predictor of each newly observed excerpt
  its update. One update in either learning arm, two forecasts in all arms.

Measure before training and after 512, 2,048 and 6,144 updates. Stop a
training arm early if any old loss rises by more than 0.15 bits per
byte or H costs over 0.15 more than Frozen. Test whether Winner saves
at least 0.03 on held-out H at the end, with at most 0.03 loss on
**each** old probe, in both starting orders. Report if Winner also
saves during learning, and compare the same measures with Random.
Check if at least 90% of Winner updates go to the branch that scored
best on the original G test before training. This is descriptive only.
A gain on H cannot establish generality beyond this related source.

Verify start hashes, optimizer clocks, exact inherited scores and
that every selected branch is correct. Run the entire comparison twice,
including optimizer state, online traces, final weights and scores.
