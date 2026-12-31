# F564 · Move the reset away from the story ending

[F563](../00563-recsa-lookback/README.md) saw exactly 128 scored
tokens after an interruption with the first 32 or more returning
tokens already in view. Its four-bit rule skipped 71% of intact
calls while retaining 97.53% of the gain. Could the result depend
on starting fresh at the right moment?

## Change the clock

Score **512 consecutive subwords** with the original F558 fixed
grid, 32-ID query cadence and protected local mixture. Freeze
everything. Keep the same 128 pilot and 2,048 reporting stories and
the same 15,744-ID fixed bank, placements and filler. In each group
of 128 stories, permute offsets u = 0 to 127 using seed 5641.
Place the end of the story at position 384 + u in the stream
(exclusive). Start the stream correspondingly earlier. Fill the
remaining 128 − u positions with a common continuation from F257
open training text at 374,000,000 + 128 × row. All passages and
appendices within each triplet share target words after resumption.
The return is unannounced. Scored endings are the 128 tokens already
examined by F558. They can straddle reset windows and query times.
Label placement is for evaluation only.

Every 32 subwords use the last 32 already visible as a question.
Read the first-ranked neighborhood. Use the 96, 32, 512 and retrieved
prompts of F558. Both outer odds reset after 128 predictions according
to the stream clock, independent of story position. Compare the same
four strategies on those prices.

* **Always** and **Local** follow F558.
* **History** keeps F563's four-bit threshold. At every scheduled
  128-ID reset, use the preceding 32 visible prices within the
  512 and 96 local prompts, exactly as in F563. Accumulate further
  local price differences within that window. Skip means both
  mixture branches use Local. No use of the label for any decision.
* **Equal** is the same with the zero-bit cutoff.

The primary comparison tests the effect of running this architecture
with arbitrary reset phase. Target token identities, archive and
model weights remain fixed. Past local and retrieved prompts will
vary with position. Additional timing controls can use the same
prices later. No new training, closed data or generation.

## Measure

Use cost per subword, primarily the *same* 128-token ending in each
triplet. Report the entire 512-ID run and first 32 after the return
separately. Report four phase quartiles, call counts for all 512 and
the ending weighted by number of ending tokens served, first contact
with the source, search work and reader work. Count all 16 lookups
for the replay and distinguish those a deployment would need.
The guaranteed cost versus Local512 applies across the four complete
windows. It does not automatically extend to the highlighted ending.

Require History on interrupted endings to retain at least 60% of
F563's .06939 saving over Local and 60% of its source-specific saving
(Interrupted minus Removed). Use the exact paired F563 values. Require
both paired retention margins to have nonnegative lower endpoints.
Demand mean intact and removed cost against Local512 within .005
including upper bounds, on the endings and across all 512. Separately
test if the gate skips at least 40% of intact ending coverage while
retaining 80% of Always gains on interrupted endings, with nonnegative
lower bounds for both margins. Point misses are negative, interval
misses inconclusive. Bootstrap whole matched triplets 5,000 times
with seed 5642. Equal and phase dependence are diagnostic.

## Controls

Reproduce the fixed placement sources and reader and the F563
admission decisions before using them as references. On a forced
phase-zero sample match all four aligned choices and costs of
the ending. Confirm disjoint pilot advantage, scalar tree searches,
availability of all key and question windows and future perturbation.
Verify phase coverage, identity of final 128 labels, calls, pricing,
bounds and decision logic. Repeat the entire search and forecast
in a new process, plus independent CPU checks of prompt hashes,
costs, sample keys, visible margin timing, posterior and crop logic,
paired uncertainty and decisions. This still uses a known search
cadence, artificial interruptions, familiar background and the
actual preceding text. It does not measure a live cache.
