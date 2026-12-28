# 00073 · Can two senders relearn at the same time?

**28 December 2026** · [C82](../00082-ambiguous-feedback/README.md) · [C81](../00081-reader-feedback/README.md)

C81 recovered 80/80 isolated changes from upper reports. Two
mistakes on a four-cell cycle made those reports ambiguous.
Test whether one extra exchange over learned connections lets a
sender abstain safely and still learn. Withholding reports can
systematically remove the examples the sender needs most.

## What can be known locally?

Keep the exact C80 Ready starts on 8001 and 8002, with fresh
starts 8201 and 8202. Verify all 16 learned pairs and truth
tables. If a fresh start fails, do not replace it and leave
that group inconclusive. Reserve all C80 raw inputs plus the C81
episodes on each reused layout. Keep the upper layer fixed.

Each learned reader reports its correctness to its two senders
after the whole stack predicts. Each sender relays to each of its
neighbors through their shared reader the report it got from its
other reader. This gives every sender all four reports, with no
cycle IDs or positions. A cycle with no failures, or exactly two
adjoining readers failing, is compatible with at most one wrong
message. In that case only a sender with both readers failing
is wrong. Otherwise the cycle abstains. Provided there are at
most two wrong senders, these accepted corrections are exact.
The argument depends on clean XOR readers and a correct start.

## Two substitutions in each episode

Use eight episodes for each relation on each layout, indexed by
the first lower cell j from 0 to 7. Change its rule and another
simultaneously after 1–128 unchanged scenes, unannounced.

- **Adjacent** changes j and j+2 on the same cycle.
- **Opposite** changes j and j+4 on the same cycle.
- **Across** changes j and j+3 on different cycles.

Indices wrap at eight. Each choice uses disjoint original inputs.
Replace a randomly selected argument of each XOR with a different
fresh input chosen without replacement outside the original ring.
Keep all message slots. Update the true upper targets accordingly.
Every cell changes twice in separate episodes per relation.
Opposite repeats four unordered pairs with new inputs and scenes.
Use fresh raw inputs within layout, 24 fair bits, 16 distractors,
1,280 live scenes and 512 unseen final scenes. All methods share
the same streams, networks, starting candidates and probes.

## Training and controls

- **Readers** repeats C81's one-round wake and training. Infer
  an error iff both readers fail. Train from every active report.
- **Relay** requires a compatible cycle for waking and for each
  training update. Refusals give no votes or sender observations.
- **Yoked** uses Relay's local wake. From then on use Readers'
  unfiltered correction only at attempt indices where this same
  sender accepted a report in its *other* Relay episode for this
  relation. Supply this mask only upon local wake. This offline
  control matches counts within layout while breaking alignment
  with the current reports. Use all attempts on a missing mask
  and mark the comparison unmatched.
- **Direct** uses Relay's local wake then receives true lower
  correctness on every attempt. This checks the cost of skipping
  evidence. No other method receives lower labels after C80.

Each cell can wake once, starting from its original four random
senders with empty statistics on the next scene. Give it 1,024
attempts, paying for two pair checks before feedback each time.
Revise the input list every 128 attempts through 896 using C80
support and all its accepted reports. Freeze again. Track actual
wake times because trajectories can diverge. If any learner
cannot finish by 1,280, record the failure and leave comparisons
requiring matching budgets inconclusive.

## Measurements and predeclared gates

Within each group (archived and fresh) and each relation:

1. Require no false, missing or incomplete Relay wakes, no
   incorrect accepted updates, no unrelated damage and at
   least seven eighths of changed cells ending on the exact
   pair and all four votes. Use C81's upper error limits on
   affected outputs, 20% in the last 256 live scenes and 10%
   on final tests. Allow Relay at most ten points more than
   Direct in either window. If Direct fails C81's limits,
   leave the supervision reference inconclusive.
2. Require Across to match Readers and Direct exactly on
   every prediction and update without refusals. Credit
   choosing which reports to withhold on a same-cycle task
   only if accepts and checks match Yoked in aggregate and
   Relay has fewer wrong updates and fewer final affected
   errors. Credit a practical advantage over Readers only
   for fewer total upper errors after the switch and fewer
   on final probes, including collateral errors. Report ties,
   failures and costs even when the clean-feedback gate passes.
3. Score the union of upper readers of the changed cells, so a
   shared output counts once. Track all other upper answers,
   retained lower identities and actual predictions separately.
   Measure erroneous inferred corrections, accepted fractions
   conditional on a right or wrong guess, errors before feedback,
   false wakes, paid checks, messages, sorting and CPU. Keep
   probes out of learning. These episodes share initial networks.

CPU only. Pin C80/C81, verify independent reconstruction and an
exact repeat of histories, summary and viewer. Stop for input,
replay or repeat mismatch. No tuning or extra conditions.
