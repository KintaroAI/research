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
