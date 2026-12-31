# F563 · When can a long local context rule out a read?

**History passed · Blind missed the call budget** · [Plan](../tasks/00551-recsa-lookback.md) · [Checks](../tasks/00551-recsa-lookback.json)

Test whether words already seen can reduce calls on intact text
without giving up the protection and savings observed in F558.

[Reader](../dev/recsa_lookback.py) · [Decision rule](../dev/recsa_lookback_policy.py)
· [Tests](../dev/test_recsa_lookback.py) · [Audit](../dev/audit563.py)
· Source `cc7dd49d` · Tag `exp/00563`

**History skipped 71.47% of intact lookups and kept 97.53% of
the interrupted prediction gain.** It checks whether 512 recent
subwords predicted visible text at least 16 times as well as 96
recent subwords. When the longer view clears that threshold,
it skips the remote read and uses the local option for both
branches. The reader keeps accumulating the evidence as more
text arrives, including on blocks where it skips retrieval.

| Rule | Intact calls / 8,192 | Interrupted calls / 8,192 | Gain after interruption | Gain after removal | Intact cost |
|---|---:|---:|---:|---:|---:|
| Always | 8,192 | 8,192 | .071146 | .001861 | .001456 |
| History, four bits | 2,337 | 7,985 | .069389 | .001830 | .000751 |
| Blind, start after the first call | 4,508 | 8,073 | .070454 | .001836 | .001445 |
| Latest block only | 4,605 | 8,000 | .069895 | .001886 | .001297 |
| History, zero bits | 755 | 7,314 | .063232 | .001631 | .000261 |
| Rotate History across trials | 5,173 | 5,149 | .047443 | .001819 | .001020 |

All gains and costs are bits per predicted subword versus
[F558](../00558-recsa-protected/README.md)'s adaptive Local.
Every missing-source case induced **exactly the same calls** as
its interrupted partner. Both share all locally available text.
A local trigger can recognize the need for help but cannot tell
whether the distant passage is available. The zero-bit cutoff
looks attractive for a predominantly intact stream. This is a
diagnostic on reused stories.

## Results and work

History skipped 25.51% [24.92%, 26.09%] of calls across the
three equally weighted placements. On Intact the range was
70.02% to 72.85%. Intact harm fell from 2,036 stories to 1,126.
The intact cost versus Local512 was .00369 [.00354, .00382].
The margin over 85% of the original saving was .00891 [.00803,
.00976]. After subtracting the change on Removed, the margin
was .00867 [.00777, .00952]. The matched rotation cost .02195
[.01969, .02427] more on interrupted text. Rotation matches the
total budget across placements. It redistributes calls across
the three conditions, so this cannot demonstrate better choices
among interrupted cases alone. We bootstrapped 5,000 times over
the 1,024 linked pairs of triplets. Blind saved 44.97% of intact
and 15.96% of total calls, missing both budget targets.

A skip avoids 126 tree comparison scores, a question embedding,
191 prompt positions and 32 forecast projections. The local
baseline still consumes 2,932 prompt positions per story and
384 projections. History also scores 64 already visible positions.
This replay used two separate shorter forwards (95 + 511 input
positions) and precomputed all potential lookups. We measured a
decision policy and its work counts. We have no timed savings.
In particular the added work could outweigh the saved lookups.

## Checks and limits

On an RTX 4090 with a fresh OUT run `make test preflight`, inspect,
then `make run verify`. The earlier 32 words precede prediction.
Their joint-pass logits on the pilot were invariant to replacing
the future. Against the separate pass the largest mean and maximum
absolute differences were .01981 and .20313 under BF16 for the
short prompt, zero for the long one. Margins near a cutoff could
change with that implementation. Earlier local scores matched.
Skipped views could be replaced with invalid values with no effect.
CPU reconstruction and fresh replay verified prices, decisions,
posteriors and paired intervals. Both suites passed.

This uses a fixed reset at the start of each scored passage.
Recheck with unannounced resumptions and a less predictable stream
of distractors before relying on the cutoff.
