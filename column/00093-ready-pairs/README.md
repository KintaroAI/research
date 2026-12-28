# c/00093 · Should readers wait for four informative positions?

**Complete · 2026-12-28** · Source `c/00093` (`7f0783af`) · [Plan](../tasks/00084-ready-pairs.md) · [Runner](../dev/ready_pairs.py) · [Reproduce](Makefile)

**Yes for this clean one-bit walk.** Waiting for every reader
to see four positions change its answer recovered **192/192**
input sets. Stopping at scene 256 recovered 178. With two layers,
this change raised fully solved readers from 175 to **187**,
cut frozen mistakes from 1,827 to **113** and reduced live
mistakes from 52,460 to **48,884** at the same 1,024 scenes.

**The timing test passed. The perfect-network test failed.**
Five readers lacked an output example even though every sender
had learned the right rule. A direct table with the same stopping
rule solved **191** readers, made **zero** frozen mistakes and
made **25,182** live mistakes. Demand used half the frozen
table entries but twice the lookups per prediction.

[Explore all layouts and stopping rules](/home/user/data/research/column/exp_00093/001_ready_pairs/comparison.html) · [Scores](/home/user/data/research/column/exp_00093/001_ready_pairs/summary.json) · [Histories and probes](/home/user/data/research/column/exp_00093/001_ready_pairs/evidence.json)

## How the reader decides

[C90](../00090-hidden-logic/README.md) missed eight input sets.
Each missing position had flipped, but the reader's answer had
never changed with it before the fixed deadline.

Keep those twelve layouts and add twelve new ones, 9301–9312.
Each step flips one of 24 raw bits at random. Eight positions
form a hidden ring. Each adjacent pair computes an indicator
of one random two-bit pattern, optionally inverted. Eight readers
at shuffled addresses each predict the XOR of two disjoint
senders two places apart. The learner gets the raw input and
one correctness bit per reader after predicting. It can recover
each binary answer from the guess and that bit. There are no sender
labels, given connections, supplied flip indices or repeated
passes.

**Ready** counts distinct positions that changed with the
reader's answer. Exactly one bit moved and the answer is reliable,
so each such position belongs to the true set. Knowing the
set size is four makes the fourth discovery sufficient. A reader
announces at its fourth discovery. All keep counting until the last announcement
so that the pair requests can be compared together. The timeout
at 768 never fired. **Clock** stops at 256. Both rank positions by
co-change count, preferring smaller indices in ties.

**Reassigned** gives each layout another layout's stopping time.
In each group of twelve, shift times in seed order by one through
eleven places. Each shift has exactly Ready's total discovery time
and output practice. These controls need the other Ready runs.
Only one duration enters each new fit. They share layouts and
are dependent comparisons.

**Demand** requests the six pairs among each reader's four inputs.
Prefer the partition with the largest weaker request count, then
largest sum, then the fixed lottery. Merge identical pairs. For
the next 256 scenes the first subscriber reports each change of
its answer. On pair changes the sender compares five two-input
rules up to sign and locks the one with fewest disagreements.
It maps the boundary pattern to zero. Each reader then learns
a four-entry vote table. **Direct** starts a 16-entry table on
the same four raw inputs immediately after discovery. Both guess
zero until output practice and on tied votes.

## Matching the wait to the evidence matters

Each group has 96 readers, 49,152 frozen recipient predictions
and 98,304 live predictions. A solved reader needs the right
inputs, every output entry visited and all 16 assignments correct.
The audit also checks the union of true and selected inputs
when they differ. Fractional results average the 11 shifts.

| Method | Timing | C90 solved | Frozen errors | Live errors | Fresh solved | Frozen errors | Live errors |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Demand | Clock | 87 | 956 | 26,405 | 88 | 871 | 26,055 |
| Demand | Reassigned | 77.64 | 2,513.09 | 27,277.09 | 81.00 | 1,920.18 | 26,194.36 |
| Demand | Ready | 94 | 32 | 24,263 | 93 | 81 | 24,621 |
| Direct | Clock | 88 | 1,044 | 14,941 | 90 | 865 | 14,426 |
| Direct | Reassigned | 78.27 | 2,326.64 | 15,382.91 | 82.09 | 1,850.82 | 14,775.73 |
| Direct | Ready | 95 | 0 | 12,346 | 96 | 0 | 12,836 |

Both architectures solved more readers and made fewer frozen
and live mistakes with Ready than with Clock or **any** of
the eleven shifts, separately on reused and fresh layouts.
The precommitted test required beating Clock and the shift
mean on solved readers and frozen errors, without increasing
live errors against Clock.

### Earlier starts paid for later waits

Ready ended discovery between scenes 115 and 427, with a median
of 207. Sixteen layouts started early and eight late. None
stopped exactly at 256. At 256, 174 readers had seen four
informative positions. Four more selected the right inputs by
the tie break on 9308 and 9309. The other fourteen missed inputs
on 8402, 8601, 9003, 9305, 9306 and 9312. Ready solved all
fourteen with each architecture.

| Demand | Layouts | Output scenes summed | Filled readers | Solved | Frozen errors | Live errors |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Early · Clock | 16 | 8,192 | 127 | 127 | 0 | 32,590 |
| Early · Ready | 16 | 9,453 | 127 | 127 | 0 | 27,796 |
| Late · Clock | 8 | 4,096 | 62 | 48 | 1,827 | 19,870 |
| Late · Ready | 8 | 3,390 | 60 | 60 | 113 | 21,088 |

Ready saved 4,794 live mistakes on early layouts but cost 1,218
on late ones. Direct saved 4,910 early and cost 725 late. Both
methods got worse live on six of eight late layouts. On 9309
the extra wait cost Demand 401 live errors and 25 frozen errors.
Clock had guessed the inputs correctly. Waiting left one of
the other readers short of an example. These groups describe
the realized waits. They were defined by the reader signals.

## What still went wrong

All 192 Ready announcements were correct. Demand found all 192
intended partitions and all 192 sender functions up to sign,
with no rule ties. Enumeration confirmed a unique decomposition
per reader after removing sender complements. The architecture
still assumes a known number of inputs, isolated changes, the
upper XOR relation for teaching and a favorable sharing pattern.

Each remaining gap involved a single unseen output key. The
lesson counts below are a retrospective check using the final
sender tables to interpret earlier scenes. No reader received
these keys during the lessons. Reader and position indices
start at zero.

| Layout | Reader | Method | Boundary | Output scenes | Missing key | Seen during lessons | Frozen errors |
| --- | ---: | --- | ---: | ---: | --- | ---: | ---: |
| 8402 | 4 | Demand | 390 | 378 | 01 | 8 | 32 |
| 8602 | 6 | Demand | 244 | 524 | 10 | 28 | 0 |
| 9305 | 1 | Demand | 324 | 444 | 11 | 2 | 27 |
| 9308 | 5 | Demand | 292 | 476 | 10 | 21 | 29 |
| 9309 | 3 | Demand | 343 | 425 | 11 | 42 | 25 |
| 8601 | 7 | Direct | 427 | 597 | 1110 | — | 0 |

Demand lost two previously solved readers, on 8402 and 9309.
Its other three gaps were already present with Clock. Default
zero happened to work on 8602 and on Direct's only gap, 8601,
where the missing raw pattern appeared 43 times during discovery.
All 192 Direct functions and 188 Demand functions were correct
on every assignment. No Ready reader with complete coverage
or zero probe errors had a wrong function. With Clock, 14
fully covered Demand tables and 13 fully covered Direct tables
still computed a wrong function.

Replace each recipient's messages with those of an independent
donor. Demand got both answers right on **45,981/46,062**
conflicts. All layouts had 1,860–1,976 conflicts, above the
1,800 floor. Flipping one sender at a time changed 195,605 of
196,608 subscribed answers and none of 589,824 off-route answers.
The four layouts with wrong defaults failed these interventions.
The correct default on 8602 passed them but failed coverage.
**19/24** layouts met the full standard.

## How quickly the answers improve

These are frozen scores across 192 readers and 98,304 recipient
answers at common times. The evaluator reconstructs the votes
available at each time. It never teaches with the probes.

| Scene | Ready Demand solved | Errors | Clock Demand solved | Errors | Ready Direct solved | Errors |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 256 | 0 | 50,672 | 0 | 50,672 | 0 | 34,076 |
| 512 | 49 | 22,158 | 0 | 50,672 | 75 | 4,984 |
| 640 | 125 | 5,476 | 131 | 3,024 | 145 | 1,062 |
| 768 | 158 | 816 | 164 | 2,226 | 177 | 288 |
| 896 | 184 | 213 | 172 | 1,905 | 189 | 41 |
| 1,024 | 187 | 113 | 175 | 1,827 | 191 | 0 |

After 128 output votes per reader, Ready Demand had solved
114 and Ready Direct three. After 256 votes the counts were
174 and 62. These windows begin 256 scenes apart. Demand spends those
scenes learning the senders. Its 48,884 live misses divide
into 23,598 in discovery, 24,906 in sender lessons and 380
in output practice. Direct also missed 23,598 in discovery
and then 1,584 in practice. Demand's smaller output tables
learn quickly once ready but the sender delay dominates.

## What synchronization costs

For each Ready network use eight three-bit counts, saturating
at four to mark an announcement, and one shared four-bit count.
This adds 28 bits to discovery state. On an addressed synchronous
channel eight one-bit announcements trigger eight one-bit go
signals. The receiver knows the sender and scene. Those timing
and address assumptions matter. Across 24 layouts per Ready method
there were 2,078 tests for a first positive count, 768 increments,
5,589 shared checks and 384 delivered control bits. Clock knows
256 in advance. Each reassigned fit gets one shared 10-bit
duration from the bank of other runs.

Even after announcing, readers continued discovery for **19,127
reader-scenes** in total. The resulting 459,048 raw bit reads
are included below. Direct could act locally without this wait.
It shares the wait here to keep inputs and timing matched.
Every method receives 196,608 correctness reports. It keeps
192 discovery counters per layout and performs 192 rankings
over all layouts. The raw read total includes discovery,
sender induction and output practice. The first three numeric
columns below describe one frozen network. The rest total
training work over 24 layouts.

| Method | Calls | Table bits | Indices | Raw bit reads | Reader votes | Sender lookups |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ready Demand | 16 | 64 | 32 | 1,377,264 | 102,744 | 102,744 |
| Clock Demand | 16–17 | 64–68 | 32–34 | 1,476,482 | 98,304 | 98,816 |
| Ready Direct | 8 | 128 | 32 | 1,680,672 | 151,896 | 0 |
| Clock Direct | 8 | 128 | 32 | 1,769,472 | 147,456 | 0 |

Ready Demand also needed 1,152 requests and as many replies,
576 partition rankings, 384 subscriptions, 49,152 teaching
bits, 21,350 rule comparisons and 205,488 delivered sender
answers. Per layout it used 24 pair counters, 40 rule mismatch
counts, initial and previous pair patterns and 32 upper vote
margins plus coverage. Direct used 128 vote margins plus
coverage. These are logical sizes. [CPU measurements](/home/user/data/research/column/exp_00093/001_ready_pairs/resources.json)
for Ready Demand and Direct were 0.378 and 0.314 seconds in
training including logging and 0.080 and 0.041 seconds serving
recipients. These short runs do not establish a speed ranking.

**Next test.** All five missing Demand keys occurred during the
256 sender lessons. Test whether the senders can start serving
earlier, once each has just one zero-mismatch rule left up to
sign. Keep the free four-entry reader table, the same feedback
budget and a reassignment control. Check whether the readers
then see the rare keys, and charge any extra synchronization.
This is an untested proposal. Multiple simultaneous changes
or noisy reports could invalidate both stopping rules.

## Reproduction and checks

CPU, Python 3.12.3. From this folder with C90's pinned
[summary](/home/user/data/research/column/exp_00090/001_hidden_logic/summary.json)
and [evidence](/home/user/data/research/column/exp_00090/001_hidden_logic/evidence.json),
use two fresh directories.

```sh
export OUT=/tmp/c93-first REPEAT=/tmp/c93-repeat
make run verify
make run verify OUT="$REPEAT"
make compare
make test
```

Plan `cf8b8b80` preceded implementation. The initial
[viewer check](/home/user/data/research/column/exp_00093/first/verify.log)
mishandled a final newline. Correcting only that check and
rerunning gave [identical evidence, scores and HTML](/home/user/data/research/column/exp_00093/first/compare.log).
The [24 tests](/home/user/data/research/column/exp_00093/test-after.log)
passed before and after. The topic Makefile's legacy import
check ran separately. [Self-audit](../dev/check_ready_pairs.py)
independently reconstructed all 624 fits from raw scenes,
including announcements, teacher choices, ballots, probes,
interventions, costs and decisions. Both Clock methods
reproduced C90 on all twelve old layouts. Every layout had
512 recipients and 512 donors disjoint from each other and
from training. Across independently trained layouts 40 distinct
probes coincided with practice and 20 with other probes.
No weights transferred. The closed exam stayed sealed.

[Run](/home/user/data/research/column/exp_00093/run.log) · [Audit](/home/user/data/research/column/exp_00093/verify.log) · [Repeat](/home/user/data/research/column/exp_00093/repeat.log) · [Repeat audit](/home/user/data/research/column/exp_00093/verify-repeat.log) · [Exact comparison](/home/user/data/research/column/exp_00093/compare.log)

The histories, scores and offline viewer matched byte for byte.
[Offline Chromium](/home/user/data/research/column/exp_00093/archive-browser.log)
checked all 4,992 reader rows and 6,408 checkpoints at each
of five widths from 320 to 1,080 pixels. [Report checks](/home/user/data/research/column/exp_00093/check-report.log)
cover the five tables and aggregate counts. Inspect
[layout details](/home/user/data/research/column/exp_00093/metrics.log)
for every timing. Check [source hashes](/home/user/data/research/column/exp_00093/source.sha256)
from the repository root and [result hashes](/home/user/data/research/column/exp_00093/results.sha256)
from the archive root.
