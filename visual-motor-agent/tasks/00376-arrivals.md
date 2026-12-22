# Task 00376 · How often does the two-block rule miss a real arrival?

The first ordered movie got a slot at 107 in [vm-00359](../00359-twice/README.md). After shuffled clips, [vm-00360](../00360-recover/README.md) waited 1,067 chronological ticks. The second test changed both time and context. Check sensitivity across sections of the original recording that did not define those two arrivals.

## Arrivals

Take eight disjoint 4,096-frame sections beginning at zero-based Breakout position 10,096 in the vm-00336 recording. For each, restore the identical vm-00332 bank and 31 preceding E images. Compare the original order with a permutation of the same 512 groups of eight, using successive draws from one NumPy default RNG initialized at 376. Each path sees only its own 4,096 observations. Recompute the frozen reference and signatures including the E transition. These are new arrivals from an existing recording, not an independent exam or eight independently trained models. Use no switch labels in the policy or final exam data.

## Single intervention

Run the two-block rule unchanged as the primary test. In parallel change just the factor for peak motion. Require the peak one-step change to be smaller than the mean eight-step change, instead of smaller than half that mean. Keep the factor of two for geometric separation, both consecutive qualifying blocks and immediate release on strict consistency. Test both policies on all pairs. Never train on these paths. Measure time to release, purity, number of blocks, false releases, and how many correct ordered arrivals meet 100 and 500 ticks. Treat a refusal through the end as censored, never a 4,096-tick success.

Count a pair as successful only when the ordered motion is admitted on a pure block by tick 500 and the shuffled input is refused throughout. A reliable guard should pass all eight. Keep the stricter policy if relaxing permits even one additional shuffled release. Report delays and safety separately even if no policy passes. Check recomputed observations and all release decisions. Do not select another threshold on this set. Stop after this test.
