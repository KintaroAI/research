# 00059 · Can the two learners form in document order?

**2026-12-27** · [F00072](../00072-ordered-split/README.md)

The original alarm for [F00064](../00064-local-split/README.md) fired
early when reading real paragraphs in sequence. The first traces of
[F00071](../00071-persistent-change/README.md) suggest a detector that
can wait out a transient disturbance. Require verified success of its
All rule on every detector case before running. That detector needs
many more excerpts to confirm a switch. The moving average may forget
during this delay. Test whether the learner itself survives it.

## Setup

Use F00064's exact data, weights at initialization (seed 2701), rates,
models, blocked schedule, optimizer, no replay and four open probes.
The 6,144 first and 6,144 second excerpts now come in **document order**
for both S → G and G → S. Each excerpt has one input character and
128 targets. Reset the Transformer context at each excerpt as before.
Keep the same 32 subsequent alternating visits of 64 fresh excerpts.
Order and trigger both differ from F00064. Treat this as a new task
with matched controls within it.

At each initial training update give the observed excerpt to F00071's
All detector, running online. No switch clock or source label enters
the decision. Require 32 consecutive above-threshold rows after
calibrating on the stream. Only after observing all 32 may the learner
use the alarm. Compare all scores and times to F00071 as a check.
Require silence until the actual switch and confirmation within 128
new excerpts. No external resets or delayed updates.

Until confirmation, train Live at 0.001 and maintain its moving average
with half-life 32. On confirmation recruit the average as Saved.
Run both at 0.0001 thereafter. Keep Live's optimizer. Warm Saved's
optimizer for 64 of its own updates. Fixed updates Live every time.
Single uses the same Live forecasts alone. Winner updates the better
of the two predictors after each excerpt, while its forecast combines
probabilities based on earlier errors. No other changes.

## Decision

Use [F00064's predeclared gates](00051-local-split.md) unchanged except
for the 128-row detection window. Check both orders. At 512 and 2,048
stop for failed initial learning, over 0.15 old damage or over 0.15
new cost versus Fixed's pair as appropriate. Require old damage and
new cost at most 0.03 on both probes at the end of the absence and
after returns. At the end of the absence acquire at least 0.10 on
each new probe versus Live before the change. On return visits require
0.03 saving over Single, reporting the separate margin over Fixed.
Report delay, loss of each learner at formation and allocation. No
tuning on the probes.

Verify by repeating all learning, comparing states, traces, scores and
decisions. A failure calls for identifying which part failed before
varying any parameter. A pass still needs a second initialization.
