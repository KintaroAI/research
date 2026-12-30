# F427 · Protect nearby tokens and search further away at the same cost

[F415](../00415-recsa-pool/README.md) found that selecting only
the latest branches retained much of the dense model's language
quality but lost nearly every distant name. [F420](../00420-recsa-adapt/README.md)
tests the two extremes after matched adaptation. Its learned tree
recovered name wins, but its ordinary predictions still lagged.
Hypothesis: crossing an eight-token boundary removes a relevant
recent token from the exact candidate set. Reserve some of the same
eight places for nearby spans and let the remaining branches compete.

## Matched policies

Require an audited F420 run. Every layer and head retains the
same F415 learned pooler and pre-rotation keys. There is no added
window or size correction. Only branch selection changes.

* **Search** reuses the F420 Learned continuation. The current
  node must always open. Seven others win by local rotary score.
* **Near2** opens the two latest candidates, including the
  current one. It spends six remaining places on the best others.
* **Near4** opens the four latest including the current node.
  Four places remain for search. This is the primary intervention.
* **Early4** also reserves three places beyond the current node
  but gives them to the earliest available candidates. This
  controls for forcing a consistent set of exact tokens, including
  possible attention sinks. It may help in its own right.

At every level where fewer than eight candidates exist, open all.
Always open complete child sets except the partial last group. The
policies therefore score exactly the same number of valid entries
at each query. Use F420 Dense as the full reference. No labels
enter the attention computation.

For each new arm restart from F258, with F415 frozen key pooling.
Use the same 800 batches, optimizer, rates, validation rows at
0, 100, 400 and 800, terminal paired probes and stopping rules as
[F420](00408-recsa-adapt.md). There are 3,276,800 training targets
per arm. No model selection within a run. Read out losses at the
eight offsets within a group and by paired name distance. Report
visibility but let only the actual answers determine retention.

## Decision

Require Near4 to save at least .02 bits per ID over Search,
the acceptable dense gap in F420, and have a positive savings
interval against Search and Early4. It must keep at least 95% of
Search wins in total and clear all three F258 floors 80, 80, 128.
A point miss is negative. A bound miss alone is inconclusive.
Report Near2 by the same rule separately. Report the F420 goal
of 90% of concurrent Dense with at most .02 extra bits and the
three band floors. Compare loss gains in the first and final two
positions as a diagnostic, and on positions with 256 or more past
tokens. Use F415's 5,000 paired percentile draws of stories or
complete text windows, seed 4152. This test cannot establish speed
or extension beyond the trained length.

Before training match F420's original batches, schedules, model
and traces for Search. Check against independent unpadded ranking
at exact and partial boundaries, coverage and work counts, future
edits, early and recent minimum inclusion, and gradients through
unopened nodes. Match the frozen F415 sample scores and reproduce
the continued Search and Dense predictions on all three bands in
a small sample. Require a disposable update to move only backbone
parameters for each new policy. Stop on a failed check, nonfinite
training, validation above four bits, failed replay or deadline.
Reload all checkpoints, verify outcomes and independently audit
raw arrays, exposures, intervals and decisions on CPU.
