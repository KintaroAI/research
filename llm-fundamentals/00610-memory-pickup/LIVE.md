# Reproduce the same decisions through the notebook

F610 measures two spellings and two schedules. A real notebook contains
one spelling and the actual visits. The export check reproduces each
book search on that path with the saved model calls. The remaining
integration risk is that the live model can make different choices.
Live calls use smaller batches, encode stored text again and avoid
future candidates entirely.

After the full GPU replay, run the same book requests from F610 as
individual commands against a local copy of the exported notebook. Use
the actual frozen reader on GPU 0 with no other model work at the same
time. Keep one model loaded. Send no expected answer, record number
or proposed visit. Each invocation gets only the already observed
fragment, the book, the time cutoff, and the two name choices for
the full returns. Do not write to the archive during these checks.
Verify its hash before and after.

* Reproduce the four original return points, in order of observation
  time. The earlier full return is followed by the eight-word, 24-word
  and full later returns. At each point submit one command per story
  in original panel order. The original contest over 16 notes and
  four passages and both name option orders are unchanged.
* Require the same 16 lexical candidates in the same order and the
  same cutoff for every request. Check the selected address and
  follow the accepted name into the corresponding visible visit.
  Record all disagreements with the measured selection, name and
  visit at the stored spelling, including declines and accidental
  correct guesses. Count changes in the note order separately.
  Check the output of every lookup against a plain timeline scan.
  Recompute the model score gap from each live list.
* First check the 24 pilot stories, including the three original gap
  bands. Stop on a broken index, a time or evidence violation, or a
  failure to reproduce 22 of 24 final passage choices and decisions,
  including at least six per band. Do not expect identical floating
  point values across batch shapes. Establish throughput using these
  actual commands before the larger replay. Keep the 08:00 stop and
  the existing ledger deadline.
* Check every command on the 384 main stories. Repeat in a fresh
  process and compare the commands and responses byte for byte,
  excluding time measurements. If they differ, preserve both copies
  and report the discrepancies. Report request times as observed on
  this one machine, with generation of cached notes excluded.

This checks deployment fidelity for the already measured procedure.
It does not introduce a new ranking policy or change the research
targets. It cannot independently confirm any confidence threshold.
The optional minimum gap and draft features stay off. They have
separate software tests and a small local example.

## Check the writer during actual use

The export above imports precomputed notes. To check the remaining
software path, rebuild a fresh local database using only public
commands, in original order. Keep exactly the same observations,
model, spelling and calendar. This is an integration check on the
stored archive. It does not enter any study score.

1. Use the pilot first. Append each observation individually through
   a long-lived process. Interleave batches of at most 32 summaries
   with new writes. Probe the first pending passage in each block
   by an exact excerpt. Compare the opt-in pending fallback against
   the identical original-only command on that list. Without opt-in,
   missing notes must fail explicitly. Do not test accuracy on these
   maintenance probes.
2. Restart the process with a partial backlog, after the initial
   window and after the updates. Verify the committed prefix after
   restart. Revisit the same first-window request, actually follow
   the earlier and updated visits, and repeat status, note and original
   reads. Refuse an out-of-range observation and check that no read
   advanced the clock. Count all writes and all versions exactly.
3. Compare every stored source fingerprint with the original. Check
   every indexed word, pair, timestamp and fact against the exported
   archive in both directions. Compare natural and masked note strings
   separately. Small decoding differences due to batch shape are
   possible. Report them and preserve the live notes. Require exact
   repeatability of an existing note under a no-op catch-up.
4. If the pilot passes, replay the first 16,384 main passages, the
   revised facts and at least one more block of 256. Reserve 25%
   over the observed throughput, plus 10 minutes for checks. If
   the estimate is too long, stop with the pilot. At the first main
   window reprice the remaining blocks with the slower of the pilot
   and measured rate. Finish the full 65,536 only if it fits before
   13:25 UTC, ahead of the ledger deadline. Log any stop or failure.
   The current user-facing software can retain a divergent note
   without changing the authoritative measured archive.

No new intervention arms, training, prompt selection or changes to
the benchmark. Test the one model on GPU 0, serially. The caller
schedules maintenance explicitly, so each command can block.

Each block is 256 passages. Start with word indexing, enable the
optional pair directory at the last 256 to exercise both deferred
indexing and live updates while limiting SQLite page writes. Measure
time in a local temporary directory, with the model loaded once per
process. On the same machine drive the already compiled implementation
without server, network or other GPU work. Compare the same first
request across restarts at its original cutoff. No requirement that
the model's selection agree with the correct answer. Verify the
version of any selected key independently.

## Verify restoration of a notebook

The incremental pilot preserved all records. Regenerating summaries
for the same passages in smaller groups changed 458 natural notes and
498 masked notes. In total 681/2,048 passages differed in one or both
views. This motivates an additional **software check**. The stored
writer ID identifies the recipe. It cannot promise a byte-identical
regeneration in a different batch.

Keep both archives. Exercise the same CLI, spelling, calendar and
requests as above. Save a local SQLite snapshot of the original export
and of the incrementally written notebook. Verify each without a
model. Do not regenerate notes on restoration or put test requests in
the database. Repeat the original export's 4-stage command log from
the snapshot using the final CLI. Require byte-identical requests
and responses. For the incremental database, test the complete
first-window requests only, since the second window can be incomplete.
Require the same lexical candidates as the export and check the
source and fact used by each answer. Record any changes in note
strings, reopened sets, chosen originals, decisions and correct keys
against the corresponding saved live commands. Repeat the incremental
requests in a fresh process from the snapshot, requiring byte identity
with those from the same incremental database. Count losses and gains
separately. No change to the study comparison or success criteria.

Start from the 24 pilot stories. Stop for an integrity or evidence
failure, altered original data, changed commands or failure to replay
an exact saved snapshot. If all these pass, use measured pilot time
multiplied by 16 plus 15 minutes of transfer and audit allowance to
decide whether to include the 384 main returns before 13:25 UTC.
Only one GPU job at a time. Preserve failed checks and logs.

## Keep the writer's groups stable across idle turns

One more reproduction risk is that a user might have only 17 new
passages when idle time becomes available, then another 55. Running a
partial group of 17 and starting a fresh group afterward changes the
neural batches. Preserve existing summaries by default. Also support
waiting for whole groups of 32 consecutive passages from the start.
A caller can still ask a question while the last group is incomplete
by requesting originals. No existing note may be replaced.

Exercise this scheduling option against the **existing** incrementally
written archive, not against a new model or evaluation. Rebuild just
the note cache in a temporary copy of those same observations. Give
the public command deliberately irregular visible cutoffs and work
limits, including partial groups, facts between groups, an interruption
and a restart. Require exactly the same groups of 32 as the original
incremental write. At each step verify the work bound and visible
cutoff. Require identical source hashes and both saved note strings for
every passage in the same order, with no changes to observation counts
or original text. Treat an output difference as a reproduction failure.
Do not claim identical notes for different devices or runtimes.

First require a complete match on the existing 2,048 pilot passages.
Reserve 25% over measured pilot time per passage plus ten minutes for
copies and checks before attempting all 16,640 incrementally written
main passages. Respect the single GPU and 13:25 UTC operational cutoff.
This check cannot change any scored study result. It does not examine
a new selector, retrain weights or consult other examples.

## Can observations still arrive while a group is being written?

Check the existing two processes on one local file. Use only the 2,048
original pilot passages and 32 facts. One process is the sole appender.
It also does CPU reads. A second process uses the single GPU only to
backfill summaries. It has no conversation or activity of its own.

* First append 256 passages and the 16 initial facts. Let the GPU
  backfill those passages at that cutoff in groups of 32. Once the
  appender sees the first committed group, append the next block and
  check historical and present reads. Repeat until all eight blocks
  have been written. Write revised visits at their original position
  while the second block is being summarized. Restart neither process.
* For each of the first seven turns, require a successful observation
  write and an original read after the first group is visible and before
  the last is visible. Check that the summary batch ends at its original
  cutoff. Check both versions of every updated fact. Measure how many
  of the writes and reads can finish in that interval. No latency target.
* Finish the last backlog, check the archive and compare every original,
  time, fact, posting and both note views with the serial pilot. Any lock
  error, overwritten row, gap, shifted answer or unexpected change to
  the generated notes fails this check. Preserve failures. This is a
  software test on one machine. It grants no second GPU process,
  new benchmark policy, score or training. Keep the same stop time.

### First concurrent check failed

The initial check in `b3dcfb81` failed on the first summary command
with SQLite reporting that the database was locked. The foreground
completed all 512 passage writes and reads from the first two blocks.
No successful final comparison. The logs are under
`pilot/overlap-failed`. SQLite permits only one write transaction
at a time. Repeated short appends can leave narrow gaps between writes.
Try acquiring the lock for a note transaction at short intervals
within the existing timeout. Never retry a transaction after it
begins. Keep all timings, validation and success requirements above.
Run the identical check again from an empty temporary database.
