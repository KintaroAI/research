# F461 · Teach one head where the evidence was during training

[F438](../00438-recsa-force/README.md) supplied a correct address at
test time. [F446](../00446-recsa-resume/README.md) upweights the
repeated word without telling the tree which branches would help.
A selected branch gets gradients through its contents. There is no
ordinary gradient through the top-eight choice. Test whether teaching
that choice at training time changes autonomous predictions.

## Same reader, one auxiliary loss

Use the F435 LearnedLong starting weights, fixed F415 pools and
exact F446 interrupted examples, token loss, optimizer, rate,
32,768 updates and evaluations. Repeat its LearnedResume procedure
with an additional objective for **head zero of the final layer**.
No extra model, parameter or inference work. The deployed forward
pass and all its derivatives through visited contents remain
unchanged. Add .02 times the mean of three cross entropies at
the one repeated-word question in each training row.

At 4,096 tokens the reader starts with 64 summaries each covering
64 positions. It normally opens eight, then eight finer groups.
For the auxiliary loss only, supervise the address of the earlier
matching mention at each of three resolutions, 64, 8 and 1.
Use the original head's scores with the same relative rotations.
Score completed groups at the two internal levels. The current
group already has a reserved opening and is excluded from those
losses. At the leaves include all visible candidate tokens.
To give a useful learning signal even when the reader takes a
wrong turn, the auxiliary path includes the desired and current
groups and spends its other slots on high scoring candidates.
Reuse the causal scores for all eligible competitors. Select
discrete candidates without derivatives. This is a supervised
experiment about access. It grants more information during
training than a language model gets from its usual loss.

* **Address** uses the actual earlier mention in F446's data.
* **Offset** uses the same loss with bit 6 of the token address
  flipped, always exactly 64 positions to one side. It keeps
  alignment within a block and the rough distance, shifting
  both ancestor groups. The displaced address may still have
  useful information. Require both possible addresses to be
  complete, earlier groups. Neither changes the language target.
* **Plain** is the existing F446 LearnedResume checkpoint with
  no auxiliary term. Match every row, count and schedule.

## Decision

Use the original F431 development stories and ordinary F435 report
data. Test the terminal checkpoint. Record 4K and 16K exposure of
the exact group for all 256 edits separately in the trained head
and in any head, both before and across the interruption. For
the mechanistic claim require Address to open the correct group
on at least 64 of 256 interrupted 4K questions and 32 more than
both controls in the targeted head. Require at least ten more
strict two-edit wins than both and a positive lower paired 95%
bound for each advantage. Group edits by story as in F446. A
group opening by itself cannot establish recall.

The primary practical claim additionally requires at least 32
interrupted wins and F446's original retention guards against
both LearnedLong and LearnedIntact. These are 90% of intact 4K
and full original paired wins and no more than .03 extra bits
on ordinary 4K text. Report the 16K extension separately with
20 wins, ten extra and a positive paired lower bound there
versus both controls. Report the two comparisons with 5,000
paired resamples, seed 4352. Missing a point threshold is
negative. Missing only a bound is inconclusive. Open stories,
one training stream, possible nondeterminism of atomic sums.

## Qualification and reproducibility

Confirm all F446 rows and addresses, checkpoints, starting
validation and 4K controls. On fixed scores check group selection
and losses against an independent implementation. Verify future
isolation, causal openings and finite, nonzero gradients. Verify
that switching between the two training labels leaves ordinary
logits identical. Test thresholds and offset limits independently.
Stop for nonfinite gradients, validation over four bits, failed
replay or timeout. Save intermediate checkpoints and telemetry.
Require a fresh evaluation of checkpoints and independent CPU
checks of practice, access counts, paired intervals and verdicts.
