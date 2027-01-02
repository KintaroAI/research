# F657 · Did predicting the missing paragraph help at the last two cuts?

In [F625](../00625-e5-latent/README.md), J was trained to predict
a hidden center from its neighbors as well as to find relevant text.
S used the same schedule and predicted a displaced center from the
same article. J lost the independent test of the third merge against
S by 16 questions, yet gained 35 after the entire search. Which
decisions account for this difference? CPU diagnostic, 25 minutes,
no training, no new data, no closed exam.

## Separate construction from selection

Create two sets of summaries over the same leaves in the same order.
Each model computes its own pairs, quartets and octets, recursively.
Do not pass one model's children into the other model. At lookup,
choose either model's stored scores at each of the three cuts. SJJ
uses S to choose 32 groups of eight, J to choose 16 groups of four
from those, and J to choose eight pairs from their children. In all
conditions score original windows in the selected pairs and return
up to four distinct addresses. Run all eight combinations. Require
identical earlier choices whenever only later decisions differ.

Use the three 1,024-window F619 article archives, all 8,439 questions
from 44 held-out articles, and the 500 open LongMemEval histories.
Count all required supports among up to four returns on each of
470 labeled histories. Keep 14 known impossible cases in the denominator
and count work for all 500. Measure support survival after each cut,
top-four completion, work and single versus multiple source performance.

## Admission

Pin F625 and reproduce both original methods, the same-article
displacement construction, article order and disjoint splits. Require
the same flat result, original direct and routed article decisions,
and LongMemEval requests, ranks, singletons, candidate counts, original
trace evidence and costs. Check a tie, an effective change at an
active node and deliberately high scores on unreachable children.
Check attribution on fixed and interacting synthetic cases.

## Decision

On each dataset, require positive lower bounds on final complete
retrieval for SJJ against **both** SSS and JSS. A pass on both datasets
supports the claim that using J for the last two decisions explains
more improvement than using it for the first decision alone.
Report JJJ against SSS too. Use 20,000 paired bootstrap draws with
seed 657, resampling articles or labeled histories. Endpoints are
already known. Results are explanatory and need independent replication.

Show the twelve one-cut comparisons and average the marginal change
in top-four hits from switching each cut over all six orders of
conversion from SSS to JJJ. Check exact per-query additivity. These
diagnostics include interaction effects and have no multiplicity
adjustment. Charge reachable comparisons separately from offline
exhaustive scoring. Reconstruct selections from the saved score
tables independently. Do not infer execution speed, a specific
training gradient mechanism or that a missing word was understood.
