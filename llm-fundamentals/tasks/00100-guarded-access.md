# F00112 · How much evidence should an updated child need to answer?

**28 December 2026.** In [F110](../00110-one-challenger/README.md),
the later version of the busiest child displaced original winners on
16 of 512 SG respelled stories. All 16 changes hurt, raising mean
loss by 0.03453 bits per character against a limit of 0.03. That
trajectory let all four children learn. [F111](00099-one-learner.md)
proposes directing all subsequent practice to one child. Its outcomes
are unknown when setting this rule.

## Decision fixed before scoring

Require an extra **two bits** of evidence to accept a challenger.
There are four original slots and one challenger. A four-to-one
preference for the best original costs the challenger log₂ 4 bits.
This is a simple fixed bias, not a fitted prior. I expect fewer
costly displacements on old skills with enough new H wins remaining.
A contrary possibility is that H needs the close calls.

Use seed 2701, final states after 65,536 H exposures and the two
earlier orders SG and GS. Keep all predictors and selector tables
frozen. No new training or changes to the archived trajectories.
Use Table 25 to offer two or four F109 originals on each excerpt.
Identify the best eligible original using cumulative log loss on the
first 32 targets, first index on ties. Always invite the challenger.
Define its advantage as original loss minus challenger loss **summed**
over that prefix in bits. Predict only the following 96 with the actual
preceding characters. Source, spelling and future labels stay hidden.

| Method | How to predict the continuation |
|---|---|
| Original | Keep the best eligible original |
| Current | F109 Table's current four under the same selector, no originals |
| Alone | Only the challenger |
| Plain | Use the challenger if its advantage is strictly positive |
| Guard | Use it only above +2 bits |
| Loose | Use it above −2 bits, the opposite bias |
| Half | Average the same two predictors' probabilities equally at every target |
| Adaptive | Begin the suffix at equal weights and update by each observed target likelihood for the next character, with zero switching |

Mixtures combine the best eligible original and challenger. Neither
uses the prefix as additional mixture evidence. Verify that Adaptive's
cumulative suffix loss is at most one bit over either expert. Charge both
full passes to both mixtures. Record weight storage, prefix forecasts,
forward targets, assignment changes and helpful or harmful switches.

## Principals and controls

The primary case is **F111 Most**, chosen by the highest update count in
the first 64 Table decisions. Use F111 Least at the same cost and F110's
retrospective Most from F109 Table as controls. Evaluate both orders in
each. Check reconstructed development losses and unguarded choices
against F109, F110 and F111 archives. The primary decision uses only the
preselected Guard on F111 Most. Report all methods with the same tests.

Apply these gates in **each order on each set**. Bits per character,
lower is better.

1. Reduce H loss relative to Original by at least 0.03.
2. Stay within +0.03 of the F109 Table Current reference on H.
3. Keep **each** old probe within +0.03 of Original.

Require all four cases to qualify. Call the change a rescue only if
Plain missed the joint test. Claim a consistent retention advantage
over both equal-cost alternatives only if the worst old change falls
strictly against both Plain and Loose on fresh probes in each order,
with H within +0.03 of Plain. No threshold search, retries with
different samples, tuning on probes or closed exam. Treat a comparison
with unchanged assignments as uninformative about displacement.

## Separate development and confirmation

Development uses F109's six old probes (S, S i/o, G, G i/o, End S and
End G) and H. These include the cases behind the proposal. Confirmation
uses a new passage sample on the same fitted learners, with four old
conditions and H. For uncertainty give exploratory 95% paired percentile
intervals for Guard's changes against Original and Plain, and against
Current on H. Resample passages within each probe 4,000 times with seed
2945, sharing draws across rules, orders and paired spellings. These
intervals do not include training variation.

Use sampling seed 2944, F101's Gutenberg 100 grid and distinct records of
GPT-4 and GPT-3.5 stories in data06. Draw 1,024 fresh S and 1,024 fresh G
bases. Render ordinary and exchanged spelling for each. Draw 1,024 H
passages in ordinary spelling. Reject shared 48-character runs against
the training and probe history of F64, F101, F102, F107 and F109 and
among fresh excerpts, including any 48-character match between paired
spellings. Record rejections, offsets and hashes. This strict check may
underrepresent pairs with long stretches untouched by the exchange.

Stop on leaked data, mismatched control choices or scores, nonfinite
losses, mutation or a failed mixture bound. Reconstruct independently on
CPU. Use the original GPUs for frozen fresh forecasts only. Repeat the
analysis from the independent F109 and F111 reproductions. Report both
the coverage and cost of any improvement before suggesting further work.
