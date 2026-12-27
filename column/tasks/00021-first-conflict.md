# 00021 · Can one early contradiction be absorbed safely?

**2026-12-27** · [Column 30](../00030-first-conflict/README.md)

[Column 29](../00029-error-reserve/README.md) recovered from a broken
shortcut within 12 updates in every comparison. It still failed on total
errors. At scene 43 a corrupted bit sent a useful pair from +12 to −4
after only 13 observations. Collecting four consistent observations
took 126 scenes. A mature pair at +16 would have absorbed the same
conflict without losing priority. Does extending that protection to
every new pair prevent early losses without protecting bad rules too
long?

## One initialization change

Compare **Votes**, **Reserve** and **Full**. Full starts every receiver
at +16 instead of Reserve's zero. Both add one after each local update
unless the minimum number m of contradictions over the ten genuine
two-input Boolean rules rises. In that case subtract 16. Clamp the
balance to [−16, 16]. Inactivity changes nothing. At zero or above a
live pair is ready. Negative balance lowers priority but permits learning.
Votes ignores the balance.

With identical observations Full changes the first conflict only when
fewer than 16 consistent updates precede it. Until then both pairs are
ready. After that conflict Full is exactly at zero. This is equivalent
to using Reserve and flooring the first drop at zero. If the first
conflict comes after 16 observations the entire subsequent trajectory
is identical given the same inputs. Earlier differences can change which
observations each pair will get later. Full adds no counters, training
examples or extra query allowance. It also protects weak and accidental fits.

Use exactly [Column 29's](../dev/error_reserve.py) majority counts,
fallback votes, priorities, ties and challenger rotation. In Reserve
and Full, readiness comes first for spatial pairs. Cues prefer more
directions with ready pairs, then more directions with complete ready
rules before applying Votes' original ranking. Every method retires a
pair at `m >= 3 + floor(n / 32)` after n local observations. That
threshold and the 16-observation scale were chosen with about 1% bad
feedback in mind.

Each scene one cue answers. It and a rotating rival can each query four
pairs in the observed direction. At most eight two-bit messages out of
225 cue and pair combinations and one external correctness bit after
the answer. Update only the receivers that were queried. No history of
examples, validation labels, hidden bit, task identity, switch time or
freeze time goes to the learner.

## Measurements

Six markers appear in varying orders with gaps. Six fair bits are
visible. A before B calls for AND of bits 1 and 2, otherwise NAND of
3 and 4. Repeat with bit 2 replaced in the target by an independent
hidden bit. During the first 1,280 scenes the order of E/F agrees
with A/B with probability 7/8 on the ordinary stream and always on
the perfect shortcut. Then 512 uniform orders follow. Cross each seed
with both visibility conditions and zero or 18 feedback flips from
`Random(25000 + seed).sample(range(1, 1793), 18)`. Use the same scenes
and flips for all learners.

Retain the seven exhaustive tests at 128, 512, 1,280, 1,288, 1,312,
1,408 and 1,792 updates. Test all 720 longer-gap orders and all 64
visible rows with both hidden values if applicable. Record all
predictions before learning, errors overall and in the final 512,
costs, cue switches, warnings, restorations, first contradictions and
their prior observation counts. Distinguish first conflicts on true
visible pairs from those on other pairs. Record any loss of a true
pair. Inspect the first different choice between Full and Reserve as
well as the previous failure at scene 43 if that stage is admitted.

Record the shift cue, A/B's spatial leaders, first warning on the
deployed pair after the shift, first cue change and first A/B answer.
Stable is the first completed update from which A/B and the correct
complete visible pairs remain selected, with any hidden direction empty.
Recovery is stable minus 1,280 with a minimum of zero. Missing stability
misses the deadline. Measure when A/B is the sole surviving cue separately.

## Gates in order

Judge Full against Votes with the unchanged Column 29 criteria. Use
Reserve as the direct comparison for the initialization effect. Reproduce
both earlier controls' full records on each admitted known stream.
At every gate require Full to respect the budget and keep each true
visible pair. Only A/B may survive at the end with exactly one correct
pair and 100% clean accuracy per visible direction, zero remaining pairs
and 75% accuracy on the hidden direction. Allow at most 53 extra true
mistakes per run against Votes.

1. **Ordinary, seeds 0 and 1.** Require all eight cases above and zero
   final 512 errors in every fully visible case.
2. **Perfect shortcut, seeds 0 and 1.** Require recovery within **32
   updates** in all eight cases. On visible runs require no leader
   changes within the final 64 scenes before the shift. Require strictly
   fewer final 512 errors than Votes in aggregate at each feedback dose
   over its four cases. At each dose require at least one visible case
   starting the shift on E/F in both methods with Full strictly faster.
   Report any other starting cue separately. Only matched starts can
   demonstrate faster recovery.
3. **Held-out ordinary, seeds 2 and 3.** Repeat gate 1 separately on
   these new seeds, using the same flip generator.
4. **Held-out perfect shortcut, seeds 2 and 3.** Repeat gate 2 separately
   on those seeds.

Stop before any stage whose prerequisite fails. Do not generate or
inspect a new stream before admission. No rerolls or tuning. Report
negative results and separate the known cases from held-out evidence.
Use CPU only. Repeat, independently reconstruct the observations,
choices, scores and decisions, verify checksums and archive a
self-contained interactive viewer.
