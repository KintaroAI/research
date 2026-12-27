# F00101 · Can a frozen specialist raise two more precise predictors?

**27 December 2026 · Approved first split.** Start with [F64](../00064-local-split/README.md)'s
two trained 562,176-parameter Transformers, seed 2701 in both original training
orders SG and GS. S is Shakespeare and G is GPT-4 TinyStories. The earlier pair
divided the sources. Can the children now learn finer distinctions? The alternative
is that four competitors suffice or the frozen gate blocks the right child.

## One new generation

Use one shuffled stream of 4,096 distinct excerpts, equally divided between S, S
with i and o exchanged, G and G with the same exchange. Shuffle with seed 2922.
Each excerpt starts from one character and has 128 next-character targets. Draw
disjoint normalized S windows from [Gutenberg 100](https://www.gutenberg.org/ebooks/100)
and one G window per new data03 record starting at 50,000. Exclude old passages
and training/test duplication before changing spelling. Reserve another 256 base
windows per source, each evaluated with both spellings. Also measure retention on
the 256 unchanged end probes per source from F64. No training replay, closed exam
or source or spelling labels in the models.

Freeze both parents at the F64 handoff. Each has two independent descendants,
including copies of the optimizer and clock. For each parameter tensor use opposite
Gaussian shifts with RMS 0.001 times its RMS, seed 2923. Compare the following.

- **Pair** continues the two F64 models with no split.
- **Flat** competes all four shifted children directly.
- **Tree** first selects one frozen parent, then one of its shifted children.
- **Twins** uses the same tree with identical copies at birth.
- In frozen evaluation also score the original **Frozen** pair and supply the
  correct source parent to Tree as a diagnostic. Compare with selecting freely
  across the same four Tree children. Neither diagnostic changes training.

Use the least cumulative loss on the first 32 targets for each contest, with
first index winning exact ties. Lock the route to predict the remaining 96.
After observing all 128, update only that winner on the whole excerpt at F64's
0.0001 rate. Score before learning. Match 4 candidate predictors per Tree, Twins
and Flat decision, 2 for Pair. Report storage separately from forecasts, backprop
and extra evaluation calls. Both orders share stream and probes. Assign SG to
GPU 0 and GS to GPU 1. Compare arms within an order.

## Decisions before looking

Check at birth and 128, 512, 1,024, 2,048 and 4,096 updates. Stop for leakage,
nonfinite losses, changed frozen state or invalid clocks. Finish even if a child
goes idle. The primary read is mean held-out suffix bits per character, lower is
better, weighting the four conditions equally at 4,096. Keep F98–100's practical
0.03 margin. In each order distinguish three claims.

1. **Useful split.** Tree saves at least 0.03 over Pair and Frozen. Each
   unchanged end probe stays within 0.03 of Frozen. Report the per-condition
   costs, switches, update shares, detector accuracy and prefix margins.
2. **Distinct children.** For each selected parent, both children must get
   at least 10% of that parent's updates and 10% of its new test routes, and
   each must beat its sibling on its own routed suffixes. Require a mean gain
   of at least 0.03 per parent over reassigning the same counts randomly
   within that parent. Report the exact permutation expectation. Test the
   shortcut of always selecting the better single child per parent. Inspect
   outcomes by true source and spelling. A missing group is inconclusive for
   its skill and fails the growth gate. The 10% floor flags near-collapse.
3. **Useful hierarchy.** Tree must additionally save at least 0.03 over Flat
   in each order before growing deeper. Compare Twins with Tree to isolate
   sensitivity to the initial perturbation. Report supplied-parent and free
   routing effects separately. They only change access after training.

No third generation unless all gates pass in both orders. Treat one initialization
and two correlated orders as a pilot. The freeze time is supplied. Autonomous split
timing, natural subtopics and pruning need separate evidence.
