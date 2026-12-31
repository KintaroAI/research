# F564 · Does retrieval help when the reset moves?

**Retrieval and call reduction passed** · [Plan](../tasks/00552-recsa-phase.md) · [Checks](../tasks/00552-recsa-phase.json)

Use a rolling stream of 512 predictions with the same story endings
placed at different offsets relative to the reader's clock.

[Reader](../dev/recsa_phase_read.py) · [Timeline](../dev/recsa_phase_data.py)
· [Statistics](../dev/recsa_phase_score.py) · [Runner](../dev/recsa_phase.py)
· [Tests](../dev/test_recsa_phase.py) · [CPU audit](../dev/audit564.py)
· Source `80dc95d1` · Tag `exp/00564`

**The four-bit rule retained 69.2% of its previous gain when the
reader could no longer count on a reset at the start of the
evaluated ending.** It saved .04802 [.04504, .05109] bits per
subword over adaptive Local. Removing the earlier passage reduced
this to .00100. The paired difference was .04701 [.04404, .05006].
The intact cost versus Local512 was .00430 [.00400, .00460].

| Bits per ID on the same 128 ending tokens | Interrupted | Removed | Intact |
|---|---:|---:|---:|
| Local512 | 2.91773 | 2.91773 | 2.47415 |
| Adaptive Local | 2.73993 | 2.73993 | 2.47762 |
| Always read | 2.68550 | 2.73875 | 2.47929 |
| History, stop at four bits | 2.69191 | 2.73893 | 2.47845 |
| Equal, stop at zero bits | 2.69721 | 2.73881 | 2.47793 |

History skips the lookup if 512 recent tokens explained visible
words at least 16 times as well as 96 recent tokens. This starts
with the last 32 observed words before each scheduled reset, then adds
the evidence from subsequent local forecasts. It never sees the
interruption flag. Read decisions cover 32 subsequent predictions
and their influence on the ending is weighted by actual overlap.
History served 89.01% of interrupted ending tokens and 32.73% of
intact tokens with a memory. It gave up .00641 [.00515, .00783]
of the .05443 Always gain. The zero-bit rule covered only 9.96%
of intact endings and saved .04272 on interrupted endings.

### Adaptation after the return

Every story got 512 consecutive predictions. Its ending fell
at one of the 128 phases of a fixed clock. Savings over adaptive
Local were .05553, .03862, .04356 and .05437 in successive phase
quartiles. The first 32 returning words saved .02501. On interrupted
endings 463 stories lost probability against Local. On intact
endings 1,373 lost.

| When the first post-return read overlapped earlier story text | Always | History | Equal |
|---|---:|---:|---:|
| Within 64 tokens | 1,639 | 1,344 | 1,091 |
| Before the story ended, of 2,048 | 1,968 | 1,915 | 1,801 |
| Median delay among reached stories | 39 | 47 | 55 |

Contact can mean a single token of overlap. The measure is sensitive
to the 32-token schedule. The four complete windows include filler,
the return and text following the story. Across those 512 positions,
History improved over adaptive Local by .01188 on Interrupted,
.00026 on Removed and lost .00062 on Intact. It beat Local512 by
.02849 even on Intact across all 512 positions, largely because
**the local mixture itself** could shorten the context at unrelated
text boundaries. That is distinct from the remote retrieval effect.

### Reproduction and limits

The trial uses actual earlier words, reused open stories and
synthetic interruptions. Search cadence and reset interval are
fixed. It simultaneously moves odds resets and lookup timing.
No new fit. Each placement required 32,768 replay lookups,
4,128,768 query comparisons and 2,048 index builds. A deployed
History would issue 63.07% of those calls in Interrupted and
Removed and 44.44% in Intact. The replay evaluated all choices
and priced visible words separately. No speed conclusion.

Run the [Makefile](Makefile) with fresh OUT on the RTX 4090 using
`make test preflight`, inspect, then `make run verify`. The
held-out supplied control beat displacement by .85862. At forced
alignment the same 96 histories matched F558 and F563 decisions,
addresses and prices exactly. Future perturbation, phase coverage,
fresh GPU replay, independent CPU checks of spans, prices, calls,
intervals, search samples and verdicts plus both development
suites passed. Intervals use 5,000 paired draws of story triplets.
