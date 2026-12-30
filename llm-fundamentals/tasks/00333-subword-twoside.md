# F345 · Practice choosing between the actual neighbors

**One stream per arm · same 3090 and checkpoint · open text**

[F344](../00344-subword-direction/README.md) found a problem in
[F332](../00332-subword-align/README.md). Its best eight-way model,
Mixed, almost always chose the same neighbor even after reversing the
request. Give it explicit practice on this choice.

## One change to the objective

Replay Mixed from exactly the F314 Eight checkpoint. Keep every F332
loss, one shared head, model size, seed, direction parameters,
8,192 batches of 32 passages of 64 subwords, clean and altered views,
teacher update at 0.004, optimizer and learning rates. Add a training
loss on the two middle children of each clean passage A B C D.

Give the student only B. Ask independently for the earlier and later
neighbor. Reuse the two existing direction embeddings and the same
predictor. Score each predicted vector against the teacher's normalized
A and C vectors. Require the two predictions to make opposite choices.
Apply the identical procedure to C against B and D. Average cross
entropy over 128 binary choices after dividing logits by 0.1 and
multiply by 0.1 to follow the contrastive scaling of F332. Do not
modify targets for the original loss. No new token inputs or classes
in the predictive path. Leave internal story seams in training as
F332 did, and remove them from the direction test following F344.

* **Coin** draws a fair bit per training passage from PCG64 seed 3451.
  When set, reverse both correct responses in both pairs in this
  extra loss. Keep the opposing labels for the two directions.
* **Ordered** changes only this bit to always zero. Compute the same
  logits, with reliable time direction.

Use the actual F332 Mixed results for no additional loss and the
F344 Sibling results for the best mean from the earlier arms. Keep
the four original eight-way forecast and retrieval tests available
for interpretation. No label or test case enters the gradient.

## Predeclared decision

On F344's 1,348 windows require Ordered to reach at least 60%
mean accuracy across both requests, above 20% correct on both
requests, both trained and reversed requests above 50% and both
sides above 50%. Require positive paired 95% lower bounds over
Coin, Mixed and Sibling for the mean. Additional safeguards against
a trivial solution follow F332. Keep at least 85% fresh whole 64-ID
returns. Allow at most a five-point loss against Mixed on this
measure, the original eight-way recognition of the hidden branch
and both the F313 and F328 cross-word eight-way panels.
A point miss is negative. Interval misses alone are inconclusive.
Report direction and retention separately, including the case of
an improved direction score with a cost to other abilities.

Use F344's 5,000 paired resamples of groups of eight and F332's
gallery and whole-passage intervals. Compare the true eight-way
teacher match, the same-side near vs far test, pooled F328 precision,
old compatible reads and direction-free visibility. No generative or
out-of-sample claim from this adaptive follow-up.

Check F332 setup identity and reproduce Mixed and Sibling directions
and original scores on the 3090. Test correct pairing, target detachment,
coin schedule and sign, alignment to the old loss, captured zero and
nonzero updates with teacher checks and synthetic gate boundaries.
Stop on any prerequisite failure, departure from the F332 batch
schedule, nonfinite output or 90 minutes per stage. Use the F332 early
stop at 4,096 if validation token accuracy was below 90% at both 2,048
and 4,096. Reject stopped arms. Verify from the saved weights and
independently count results on CPU. No closed exam.
