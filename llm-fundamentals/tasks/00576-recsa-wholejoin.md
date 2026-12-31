# F588 · A full return within one story

[F586](00574-recsa-period.md) allowed 565 of 768 target spans to cross
a story separator. Require the whole source and 128-token continuation
to belong to the same story here, choosing the valid width closest to 128.

Are the [F584](00572-recsa-transfergate.md) schedules detecting broken
words or punctuation? Repeat F584 with a sentence boundary at the
return. Keep all weights, thresholds, costs, controls and paired
criteria unchanged. This is a robustness check across panels.
Different stories and source widths preclude isolating punctuation.

Take open shard 43, first 32,000 distinct stories, following F584 for selection, tokenization and
128-ID overlap diagnostics. Scan 512-ID windows from 65,536. For
each, including skipped windows, draw one integer clock proposal
in [0,384) with NumPy default_rng(5881). Pick a valid phase in
[0,384) nearest this proposal with earlier ties. Require the ID
before the cut to end in ASCII period, first returning ID to begin
with whitespace followed by uppercase ASCII, and no double-newline
ID 2311 anywhere in A and C combined. Require an available width
96 to 160 inclusive such that the ID just before this source ends
in ASCII period too. Choose closest to 128, smaller on ties.
Skip impossible windows, use first 32 eligible as pilot, next 1,536
as main. Shift that source over exactly 4,096 earlier IDs. Removed
substitutes the same width from before the window. Score the first
128 returning IDs. This constrains the return, leaving a potential
rough splice far earlier. Report contacts for overlap at actual width.
Add four F582 schedules using archived weights and cutoffs. Detect
is primary. Peak, Total and Suffix20 are diagnostics. Require .005
bits per target over Never under interruption and .005 after subtracting
the same savings on Removed, each with positive lower 95% endpoint.
Also require positive Original net benefit, 80% of that benefit,
at most 25% of Original intact requests and at most .002 extra bits
per intact target relative to Anchor. Require nonnegative lower
paired margins for these limits. A point failure is negative,
an interval failure alone inconclusive. Use the frozen score
definitions from F579 for all schedules. No new model or closed exam.

Verify inputs and alignment, known-address ability, suffix perturbation,
call timing and decision fixtures before forecasting. Require matching
fresh predictions and an independent CPU check of the stream, costs,
decisions, calls, selected paths, voting histories and intervals.
