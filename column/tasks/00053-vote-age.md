# 00053 · Should a candidate need 64 observations before it can win?

**28 December 2026** · [C62](../00062-vote-age/README.md) · [C60](../00060-early-admission/README.md)

On C60 seed 0 at trial 640, two candidates with only 16 and 32
observations outscored useful residents. Requiring a longer history
to answer could prevent these mistakes. It could delay useful new
winners too. Does the balance favor waiting?

## One change at readout

Freeze C60's four streams, including its Merit, Early, Clock,
Early clock and Full banks. **Early is primary** because it exposed
the two temporary reversals. Report the other schedules separately.
For an independent check, generate two fresh C60 streams with seeds
4 and 5 using the C37 path, hidden start and C38 window shuffles
on the same open tiles, buttons, cue targets and frozen links as
seeds 0 and 1 respectively. Save all banks before applying the
readouts. Change no storage, eviction, update or admission decision.
One CPU run per stream. No extra reward queries or test feedback.

Compare three rules on exactly the same resident slots after each
16 trials through 1,280, including samples before 64. Rank eligible
slots by C38's Pearson score, then shorter and alphabetically earlier
representative. Count votes from zeros as observations too. Use
the saved trial count including earlier absences under Full.

- **Ordinary** uses all candidates.
- **Mature** uses only candidates with at least 64 observations in
  their current record, including the admitting trial. This is
  C38's first test budget and twice the age of the older challenger
  at 640. If none qualify, take Ordinary. Report fallback use.
- **Mask** keeps a uniform subset of the same size as Mature, ignoring
  ages. Use the same fallback. Average scores over every subset,
  never predictions. This controls for reducing competition. Under
  Full all records have equal age, so all three must agree.

## Charge for waiting

Execute each selected spelling g on 192 open tiles in gC, gAC and
BgC, checking boards, answers and donor substitutions. Reuse only
identical frozen calls on identical tiles. Score raw transfer as
correct buttons in the latter two contexts. The primary count
credits those answers **only when g spells the intended program
exactly**. Report equal effect and length separately for comparison
with C60. An equivalent program gets no primary credit. Match
Ordinary's archived winners at every sample and its raw answers at
64, 256, 640 and 1,280. Keep repeated probes explicit.

- Sum credited transfers equally over 80 samples and four cues
  within each seed. Require Mature to beat both Ordinary and
  expected Mask strictly, with no reduction against Ordinary in raw
  transfer over time or in either transfer count at 1,280. Require
  this on each archived stream and both fresh ones to recommend
  adoption. Compare direction separately on the two fresh seeds.
  A strict drop against Ordinary in credited transfer on both fresh
  seeds is harm there. Mixed signs or ties are inconclusive.
- Track first exact wins and any censored misses per cue. Split
  gains and losses on identical tests, distinguishing a delayed
  first win from a later mistake. Count transitions from exact to
  wrong with the target still stored. Fewer such reversals on both
  fresh seeds support stability separately from the adoption test.
- Report the original 640 cases as retrospective. Check the four
  prior checkpoints directly. Count slots, candidate votes and
  eligibility checks. Stop on archive or control drift, changed
  histories, leakage, or an independent recount failure. No tuning,
  additional thresholds, extra seeds or closed exam.
