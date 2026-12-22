# Task 00296 · Does a third identical copy stay available for a third skill?

In vm-00243, long Discs practice wiped out A. In vm-00250, D practice did the same. vm-00279 could recover all three skills with two checkpoints when one contained both familiar skills. Test the extra capacity in parallel with task 00295. The distinct initial conditions of vm-00279 are absent here. Will each task acquire a private home on its own or can one task consume more than one copy?

## Fixed comparison

Keep the stream, initial weights, optimizer state, frozen vision, training and open tests of [task 00295](00295-assignment.md). On the RTX 4090 repeat Error with two copies. Change only the number of copies for Three. All three compete equally. The lowest sum of latent and pixel error on the observed last eight frames wins the whole episode, with ties going to the lowest index. RandomThree uses uniform random training assignments among three copies, generator seed 296. At test time use observed errors on every open history for all three arms. Count every update, preserve inactive state and check both the choices and the models. Do not use a stream label or replay. Leave the closed exam unopened.

All arms run one seed for 816k ticks. Use identical initial D data and compare the two error rules while they have identical assignments. Use the fixed saves, visit endpoints, termination checks and readings from task 00295. Validate the two-copy replication against vm-00280 on the other card separately from the within-card comparison. Report raw differences between cards without attributing small changes to the mechanism. A new device is a numerical check on this stream, not an independent draw.

## Decision

Require 60% joint on conflicts at +7, 80% D at +7 and 45% food at +8 together at every visit end, and mean endpoint joint at least ten percentage points above RandomThree. For a meaningful capacity benefit also require that the third copy either rescues a failed endpoint without introducing a failure, or adds ten points to mean endpoint joint over the two-copy repeat. Compare to informed routing and report the worst post-acquisition reading. Identify each copy's training assignment counts by visit, and whether a previously idle third copy first updates during D, Discs, A or the return to D. Look for competition inside one visit before assuming separate experts. The extra model costs another 2,699,200 weights and two optimizer moments per weight. Even perfect retention here would leave the problem of storage growth.
