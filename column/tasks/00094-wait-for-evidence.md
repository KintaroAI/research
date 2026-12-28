# 00094 · Should a tied sender keep learning?

**28 December 2026** · [C103](../00103-wait-for-evidence/README.md) · [C101](../00101-unique-rule/README.md)

[C101](../00101-unique-rule/README.md) found an advantage over
Local at scene 640, followed by a loss at 1,024. Its only
wrong sender was forced at 256 lessons to choose between two
rules. Thirteen scenes later they disagreed. Treat repairing
that specific case as a replication check. The main question
is whether the two-layer method can beat Local on fresh starts.

## Unchanged walk and schedule comparisons

Keep C101's 48 layouts and add two fixed blocks of 96 new
ones, seeds 103001 through 103096 and 103097 through 103192.
Use C90's generator. A 1,024-scene walk flips one of 24 bits
at each step. Eight neighboring pairs on a hidden ring compute
indicators of a random two-bit pattern up to sign. Eight
shuffled readers each predict the XOR of two of those indicators
two places apart. No prior training, given connections, hidden
signs, lower labels, announced flips or replay. Each reader
gets one correctness bit after each prediction.

Use [C93](../00093-ready-pairs/README.md)'s discovery. Each
reader announces when it has seen four distinct positions
change with its recovered answer. End discovery on the final
announcement or at scene 768. Each reader requests the six
pairs on its four highest co-change counts, preferring smaller
positions on ties. Select the partition with the greatest
weaker request count, then their sum, then the C86 lottery.
Share identical pairs. As in C101 the first subscriber reports
one answer-change bit per learning sender per scene. On pair
changes compare all five genuine binary rules up to sign. Fix
the sign to zero at the discovery boundary. A released sender
serves both subscribers from the next scene. Each reader uses
one free four-entry vote table, guessing zero on missing or
tied entries and before practice.

- **Wait** keeps taking ordinary lessons until only one rule
  has zero disagreements. This is C101 Unique with the force
  at 256 lessons removed. Only senders still tied can extend
  on the clean walk. Never use a rule before determining it.
  With no unique fit by the end, leave the sender unavailable,
  record the unresolved case, and keep the reader's default.
  For evaluation use an inert zero placeholder and count no
  correctness credit for a sender with no release. Do not add
  observations or change a reader after freezing.
- **Together** uses the same releases, suppressing all output
  practice until all senders are available.
- **Move** rotates Wait's durations one through seven steps
  around the public sender cycle as in C101. Every assignment
  must preserve the distributions of both teacher durations
  and reader starts. These retrospective controls use only
  integer durations. Freeze on the assigned schedule by C86
  minimum disagreements and fixed tie order, even on a tie.
  Withhold a timing claim if a graph cannot be matched.
- Refit every C101 arm on every layout. **Unique** retains
  the 256-lesson cap. **Barrier** waits for the last capped
  sender. **Shift** rotates capped durations seven ways.
  **Fixed64**, **Fixed128** and **Fixed256** give every sender
  the stated number of lessons. **Direct** starts its raw
  16-entry table immediately after shared discovery. **Local**
  starts each such table on the next scene after its fourth
  informative change or the same timeout. Require exact C101
  scores and histories for every prior method and layout.

## Decisions before execution

Evaluate frozen predictions at 256, 384, 512, 640, 768, 896 and
1,024 scenes. Use all 512 unseen recipients per layout and the
same 512 disjoint donors. Track strict solved readers, correct
functions ignoring coverage, complete tables, actual mistakes,
live errors, sender correctness up to sign, forced stops, ties,
unreleased senders and upper gaps separately. Enumerate all
assignments to the union of true and selected inputs. A solved
reader needs its true quartet, all entries observed and a
correct function. At 1,024 repeat C101 donor substitutions and
individual flips. No test result changes the model.

1. **Primary.** At 640 scenes credit a fresh test advantage
   over Local only for strictly more solved readers and fewer
   test mistakes in each new block. Check the same criterion
   at 1,024 separately for persistence. Apply it descriptively
   to the other checkpoints and Direct. Give paired counts by
   layout and report whether each block's result survives
   leaving out any single layout. Keep live mistakes and
   function correctness separate from this decision.
2. **Effect of waiting.** Only credit a fresh repair at 1,024
   if Wait solves strictly more readers with strictly fewer test
   mistakes than Unique over fresh layouts combined, with no
   block losing on either metric. Show the number of affected
   senders and per-layout gains and losses. No fresh extensions
   or a tie makes this comparison inconclusive. Trace 10105
   separately. Test for changed forecasts away from subscribers
   of extended senders and for unchanged capped trajectories
   until a cap would first bind.
3. **Timing controls.** Compare Wait at 1,024 against Together,
   the fixed durations and the arithmetic mean over the seven
   Moves. Require strictly more solved readers and fewer test
   errors in both fresh blocks for a gain over each comparator.
   Score Shift separately. Verify exact matched opportunities
   before claiming an effect of matching timing to evidence.

Record actual CPU, teaching bits, rule comparisons, control
traffic, messages, unused deliveries, raw reads, table updates,
frozen occupancy and call counts. Raw access, candidates and
the clean upper XOR relation stay as in C101. No tuning or extra
challenge on this run. CPU only. Stop for stale starts, leakage,
budget violations, failed independent reconstruction or different
summary, histories or viewer on repeat. Retain all outcomes.
