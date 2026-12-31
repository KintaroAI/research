# F556 · Protect a reader that can already shorten its own context

[F554](../00554-recsa-reconnect/README.md) warned that a simpler
local reader could beat reopened context on interrupted text.
Use those same forecasts to test incremental value. No new fitting,
address decisions or GPU calls. A future study must confirm any
observed gains on separate stories.

## Three operations

Let M(A,B,p,h) be a mixture of two complete sequential predictors.
At each horizon of h tokens start with probability p for B, 1−p
for A. Issue the mixture, then update the weights using the real
probability each assigned to the word which arrived. Repeat with
the updated weights. A and B can themselves be mixtures, each
keeping its own state irrespective of the external weight. Only
previously observed outcomes can enter. No retrospective winner
selection. The horizon starts at the first of 128 scored tokens.

1. **Local** = M(Local512, Local96, .25, 128). This is the
   independent baseline. It pays at most −log₂(.75) bits across
   the entire sequence compared with Local512 and at most two
   bits compared with Local96.
2. **Read** = M(Local96, Tree, .50, 32). When the winning memory
   changes, give it another chance to prove itself. The Tree
   forecast includes only the selected neighborhood and 32
   recent IDs before each block, exactly as in F554.
3. **Nested** = M(Local, Read, .25, 128). It can cost at most
   −log₂(.75) bits per sequence beyond Local or .003243 per
   ID on average for any 128-ID history. It can still exceed
   .005 relative to Local512 in the worst case.

Replace Tree inside Read by Far (displaced), Adjacent (160 local)
and Local32. Compare these equal or cheaper local controls, all
with the same resets. Also keep the same tree policy but carry
the inner weight across the four blocks. Compare the raw inner
mix and an outer .125 prior as diagnostics. Separately score a
**flat** rule M(Local,Tree,.25,128). Record the weights prior to
each realized answer and the maximum single-ID cost. A sequence
bound gives no individual guarantee.

## Decisions

Use all 2,048 F554 story triplets. For the primary Nested test
require .020 bits per ID improvement over Local on Interrupted
and .010 over each of the Far and Adjacent replacements, with
positive lower bounds. Require an interruption-specific advantage
of .010 with a positive lower bound (gain versus Local after
interruption minus the corresponding gain with the source
removed). Require mean cost relative to Local on Intact and Removed
at most .005 including upper bounds. Repeat intact safety against
Local512 separately and compare gains after removing all earlier
matches. Separate diagnostic of refreshing trust requires .005
gain over carrying the inner weight and a positive lower bound
in Interrupted. Use 5,000 paired bootstrap draws of whole story
triplets, seed 5561. Point misses are negative and interval-only
misses inconclusive.

Bind verified F554 prices, reproduce both its mixtures on all
stories, establish future invariance and agreement with explicit
prefix probabilities, and check all sequence bounds and decision
thresholds. Replay with separate CPU reconstruction, including
changes in individual costs, posterior weights, intervals and
work. No closed data. Retain the distinction between selected
stories, teacher forcing, artificial interruptions and deployment.
