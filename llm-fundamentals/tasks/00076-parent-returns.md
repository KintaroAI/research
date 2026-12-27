# 00076 · Does the protected parent need to learn again?

**2026-12-27** · [F00089](../00089-parent-returns/README.md)

Through the common 512-excerpt check in F00081, F00082 and the
first trajectories of F00085, the parent never updated again after
being copied. The copy took all subsequent training that would
otherwise have gone to the parent. This leaves open whether a third
**trainable** learner buys anything beyond a frozen backup.

## Preserve the first 512 excerpts

Use the two original orders and both starting pairs in
[F00082](../00082-copy-window/README.md) and
[F00085](../00085-second-window/README.md). Start only after exact
verification of F00085. Reproduce their four-excerpt parent decision
from F00064 or F00067 with the same first 512 excerpts of X, the
GPT-3.5 stories with a and e exchanged. Check the 512 endpoint model
hashes, clocks, scores, update recipients and loss sequences exactly.
Keep all three optimizer states. Carry the actual mixture probabilities
across excerpt 512 into every visit and across all visits with no reset.
Rebuilding this initial state is a reproducibility check. Each learner
trains on an excerpt at most once along its trajectory.

## Fresh returns, one change

Alternate 64 excerpts of original GPT-4 stories (G) and 64 excerpts of
X eight times, starting with G. Take X from the next unused excerpts
of the same permutation. Use 512 fresh G excerpts from data03 after
row offset 15,000, in permutation 2903, disjoint from all earlier
training and open tests. Check for 128-character overlaps before
running. Keep all five open tests and the separate test prior. No
Shakespeare (S) return here. The earlier stages left too little fresh
training material from that text for a matched rotation. Score S for
unintended damage. No replay, source labels, switch signals or exam.

All three models predict in each condition. Use the same error-based
probabilities and tie order throughout. No model is told when a
visit begins. Score each target before revealing it. Once the excerpt
is complete, the **only change** is what to do when the copied parent
would win.

- **Live parent** updates whichever learner wins, including the parent.
- **Redirect** holds the parent fixed and updates the best of the other
  two. Same memory capacity, three predictions and one update per excerpt.
- **Skip** also holds the parent fixed. If it wins, spend no update.
  This separates gains from training the parent from harm caused by
  giving the wrong learner that update. Record the learning budget.

The parent was the G expert in three of the four starts. The fourth
(F00085 SG) copied the S expert. Report it separately. Determine roles
from earlier probes for analysis only. Never use them for learning.

## Predeclared decision

Measure the mean deployed loss before each update in bits per
character overall and within G and X. Score the original tests at 128
and 1,024. Stop any arm above 0.15 damage on any test from its 512
starting point at the early check. Restrict comparisons with a stopped
arm to the matched interval. No claim of a full pass for an incomplete
comparison. Verify allocations, scores, clocks and final states with a
full repeat. Stop on mismatches or nonfinite values.

Call renewed plasticity useful on these returns only if it saves at
least 0.01 versus **each** alternative over all visits in every G-parent
case, with no test losing more than 0.03 versus its starting point.
Report gains over Redirect and Skip separately, whether Skip can save
updates without losing more than 0.01 versus Live parent, and the
cost on S. If Redirect alone loses, avoid crediting the additional
plasticity with the harm from forced updates. This is a short test of
a particular artificial conflict on previously studied open passages.
