# F00108 · Should a backup vote whenever it runs?

**Complete · 28 December 2026** · Source `exp/00108` (`3f653fe4`) · [Plan](../tasks/00096-every-vote.md) · [Replay](../dev/every_vote.py) · [Reproduce](Makefile)

**On the same paid blocks, voting every time helped old stories in all
36 comparisons. It raised loss on Shakespeare, new stories and the incoming
stream in all 36.** The three schedules still passed only eight of twelve
cases each. Periodic votes led on spelling returns. In a separate search
using the answers, choosing different blocks for each visit brought all
four spelling cases inside the margin. One common schedule missed all four.

[Compare votes offline](/home/user/data/research/llm-fundamentals/exp_00108/comparison.html) · [Causal scores](/home/user/data/research/llm-fundamentals/exp_00108/summary.json) · [Hindsight only](/home/user/data/research/llm-fundamentals/exp_00108/hindsight.json) · [Traces](/home/user/data/research/llm-fundamentals/exp_00108/traces/)

## Change one decision

[F106](../00106-earlier-checks/README.md) ran a frozen backup on half the
targets. Some of those forecasts could only influence future participation.
Here the backup also gets a vote on those same targets, starting at the save.
Recompute the whole probability history for each condition. Keep the same
two moving predictors and their [F98](../00098-rolling-backup/README.md)
pre-update forecasts, seed 2701. No new training.

SG learned Shakespeare (S) then stories (G). GS reversed this order. Save
the backup after 16 of 20 or 40 additional G excerpts. Follow with 512
excerpts of new stories (H). H is plain, exchanges i and o, or starts each
excerpt with repeated z. Each excerpt has 128 targets. After each of these
twelve histories score 32 alternative visits per source, each starting
from that policy's final state. G and S use their original spelling. H
continues with its current rule.

- **Fixed** pays for two eight-character blocks every 32 targets from
  the save. Use offsets 0, 8, 16 and 24 equally, then eight later modulo
  32. As in F106, offset 24 skips the wrapped block in the very first frame.
- **Recent** compares the moving pair's mean loss on the last eight targets
  with the preceding 128. If it is more than 0.03 bits per character higher
  and no call is due, move the next call in this frame to now. Cancel its
  old slot. **Lag** uses the same signal 128 targets late.
- **Checked** requires the backup to have beaten the pair by over 0.03 on
  at least one of the last two completed calls. **Every** always permits
  the vote when called. Fixed with Every is [Clock](../00100-backup-access/README.md).
  Both conditions pay for the same calls. The check cannot affect its own vote.

Keep the 1/256 switching probability after each target. On joining, take
half the moving sibling's probability. Merge it back on leaving. Carry
probabilities, clock and check history across boundaries. Only completed
pair losses inform the timing rule. It sees no source IDs, switch labels
or future targets. Always, the quality reference, votes continuously.

## G stories after i/o

Mean cumulative bits per character, lower is better. Wait counts targets
before the first vote. Gaps subtract Always at 128.

| Schedule | Votes | 8 | 32 | 64 | 128 | Wait | Gap |
|---|---|---:|---:|---:|---:|---:|---:|
| Fixed | Checked | 2.51281 | 2.30263 | 2.21427 | 2.18228 | 24.80 | +0.13602 |
| Fixed | Every | 2.47211 | 2.24922 | 2.18523 | **2.16236** | 6.00 | +0.11610 |
| Lag | Checked | 2.51281 | 2.30662 | 2.21947 | 2.18615 | 24.06 | +0.13988 |
| Lag | Every | 2.39507 | 2.26052 | 2.19146 | 2.16725 | 0.00 | +0.12098 |
| Recent | Checked | 2.51281 | 2.29946 | 2.21659 | 2.18359 | 20.81 | +0.13732 |
| Recent | Every | 2.47211 | 2.24831 | 2.18922 | 2.16552 | 4.53 | +0.11925 |

Lag with Every started voting immediately on all 512 visits. At 32 targets
its mean loss was already above Clock's. The 512 visits reuse just 32
passages across four histories and four offsets. [Averaging per passage](/home/user/data/research/llm-fundamentals/exp_00108/page.log),
Every beat Checked on 32/32 for Fixed, 31/32 for Lag and 32/32 for Recent.
With Every, Recent beat Lag on 18/32 and Clock on 13/32.

**Decision.** The plan required Recent with Every to improve on its checked
control, beat Lag and Clock with Every, and pass all twelve cases. It gained
0.01807 over its control and 0.00173 over Lag but lost 0.00315 to Clock.
Keep Clock as the comparator at half access. Every timing rule missed the
G margin in all four spelling cases at every offset.

## Quality and cost across the full stream

Require the mean loss of stream H and of each visit type at 128 within
+0.03 of Always, averaging offsets within each case. The table shows gaps
with Every. All six conditions passed the same eight cases. Across offsets
0, 8, 16 and 24 the mean spelling return gaps for Recent with Every were
+0.11286, +0.10791, +0.11884 and +0.13739. Lag with Every exceeded +0.03
on H visits at four individual history and offset combinations, peaking
at +0.03155 on GS-io-20 at offset 8. Its worst case average on H visits
was +0.02462.

| History | Clock G | Lag G | Recent G | Recent S | Recent H | Recent stream |
|---|---:|---:|---:|---:|---:|---:|
| SG-plain-20 | +0.01038 | +0.01385 | +0.00978 | -0.00372 | +0.00445 | +0.00403 |
| SG-plain-40 | +0.00940 | +0.01261 | +0.00880 | -0.00368 | +0.00441 | +0.00399 |
| SG-io-20 | +0.13036 | +0.13532 | +0.12993 | -0.00286 | +0.01994 | +0.02200 |
| SG-io-40 | +0.12897 | +0.13399 | +0.13013 | -0.00284 | +0.01993 | +0.02186 |
| SG-repeat-20 | +0.01016 | +0.01137 | +0.00998 | -0.00442 | +0.01554 | +0.01648 |
| SG-repeat-40 | +0.01047 | +0.01143 | +0.01029 | -0.00430 | +0.01535 | +0.01647 |
| GS-plain-20 | +0.00386 | +0.00579 | +0.00581 | -0.00424 | +0.00421 | +0.00386 |
| GS-plain-40 | +0.00368 | +0.00566 | +0.00583 | -0.00423 | +0.00420 | +0.00387 |
| GS-io-20 | +0.10491 | +0.10970 | +0.11098 | -0.00442 | +0.02172 | +0.02296 |
| GS-io-40 | +0.10014 | +0.10493 | +0.10597 | -0.00438 | +0.02164 | +0.02291 |
| GS-repeat-20 | +0.00308 | +0.00418 | +0.00503 | -0.00547 | +0.01328 | +0.01353 |
| GS-repeat-40 | +0.00281 | +0.00363 | +0.00479 | -0.00541 | +0.01325 | +0.01346 |

Relative to Checked, Every raised average H stream loss by 0.00857 for
Fixed, 0.00952 for Lag and 0.00936 for Recent. The 36 comparisons count
three schedules on the same twelve histories from one seed. Each condition paid
for exactly 1,572,864 of 3,145,728 H backup forecasts and 64 of 128 on
each visit. Two moving predictors still run throughout. Storage is unchanged
and actual inference speed and context rebuilding were unmeasured.

## How much could better timing recover?

**Hindsight only.** The [separate evaluator](../dev/vote_hindsight.py) sees
all answers and backup scores on G visits across the four swap histories.
No causal schedule has this information. For each candidate pattern of votes
it recomputes the whole sequence probability including later effects of
splitting and merging. The first three columns of numbers start from
the actual end probabilities of Recent with Every at each offset.

| G gap to Always | One common pattern | Best per visit | Eight anywhere | Optimistic bound |
|---|---:|---:|---:|---:|
| SG-io-20 | +0.11574 | +0.02390 | +0.00408 | -0.00356 |
| SG-io-40 | +0.11437 | +0.02178 | +0.00202 | -0.00571 |
| GS-io-20 | +0.09082 | +0.02452 | +0.00142 | -0.00965 |
| GS-io-40 | +0.08582 | +0.02089 | -0.00121 | -0.01178 |
| **Mean** | **+0.10169** | **+0.02277** | **+0.00158** | **-0.00768** |

- **One common pattern.** Of 1,296 ways to vote on two of each four blocks,
  the best single schedule across all 512 visits was `0101 0011 1100 0110`,
  with 1 denoting a vote. It was chosen using the scores of these same visits.
- **Best per visit.** Choose among those same patterns separately for each
  visit. All four case means came within +0.03. With these starting states,
  reducing Recent's mean gap from 0.11925 to 0.03 would require recovering
  92.5% of the improvement available with perfect timing.
- **Eight anywhere.** Allow all 12,870 ways of placing eight paid blocks
  anywhere in a visit. The extra flexibility cut the gap further in each case.
- **Optimistic bound.** Allow up to eight voting blocks anywhere (39,203
  patterns) and any initial mixture. With a fixed pattern, summing over
  expert paths gives the full sequence probability as a weighted average
  of three probabilities, one per possible starting expert. The maximum
  occurs at a pure starting expert. Optimizing over all three includes
  states the router cannot reach. This bounds loss from below for this
  filter on these visits with at most eight aligned whole blocks of voting.
  It says nothing about arbitrary per-character selection or another filter.

There is room to improve at the same forecast cost. The diagnostic does
not supply an online signal or guarantee acceptable performance on H.

**Next proposal.** Allow each schedule to move a call across one more
32-character frame. Keep four calls per 64 targets, F106's startup rule,
the same error signal and Every. Compare with the original two per 32, Clock and Lag.
Keep all twelve cases and give the router no boundary reset.

## Reproduction and checks

From this directory use `make run diagnostic verify page OUT=/tmp/f108-fresh`
with an empty destination and the topic environment (Python 3.12.3, NumPy
2.4.2). All replay uses CPU. The first run used checked local copies of
the open F98, F100 and F106 archives. The repeat used the original paths.
Override `SOURCE`, `CONTROL` and `MATCH` to use other copies.

- The [18 tests](/home/user/data/research/llm-fundamentals/exp_00108/test.log)
  include causal scheduling one block at a time, masked unpaid scores,
  all 64 six-block vote patterns and a synthetic concentration of useful votes.
  The [CUDA suite](/home/user/data/research/llm-fundamentals/exp_00108/test-all.log)
  passed on the RTX 3090.
- The [runner](../dev/every_vote.py) reproduced all F106 check traces exactly.
  Fixed with Every matched Clock. Removing the backup hurt G by more than
  0.03 after every swap. In a [separate self-audit](../dev/verify_every_vote.py)
  the F105 and F106 alternate implementations [reconstructed](/home/user/data/research/llm-fundamentals/exp_00108/verify.log)
  all six conditions. A forward matrix calculation checked the exhaustive
  backward search. Direct replay also checked the per-visit winners with
  two of every four blocks and eight anywhere. The [report check](/home/user/data/research/llm-fundamentals/exp_00108/report-check.log)
  verified all three tables.
- A clean run [matched all 15 files](/home/user/data/research/llm-fundamentals/exp_00108/reproduction.log)
  byte for byte, including the [viewer](../dev/every_vote_page.py).
  [Browser checks](/home/user/data/research/llm-fundamentals/exp_00108/browser.log)
  covered all 4,608 visit selections and 512 diagnostics at desktop width
  and the first and last passages at two narrower widths. The closed exam
  stayed sealed.
