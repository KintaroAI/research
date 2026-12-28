# c/00072 · Can six pair histories suffice from the first scene?

**Complete · 2026-12-28** · Source `c/00072` (`c1af20d9`) · [Plan](../tasks/00063-six-from-start.md) · [Model](../dev/six_start.py) · [Reproduce](Makefile)

**Yes, if receivers keep measuring all 24 senders and can change
their list.** Starting with six pair histories reduced sampled peak
learner storage by at least **94.36%**. The compact and full starts
solved the same 128 of 128 stationary XORs and the same 118 of 128
changed XORs with sender resets. Receivers that kept the initial random
list permanently solved two in each task.

**The cost came early.** During the first 128 scenes the compact
start made 299 extra mistakes in 16,384 predictions. Over the next
896 scenes it made only four extra mistakes on stationary XOR.
For this clean task, use six histories from the beginning and keep
the sender reset for a silent rule change.

[Compare receivers scene by scene](/home/user/data/research/column/exp_00072/001_six/comparison.html) · [Results](/home/user/data/research/column/exp_00072/001_six/summary.json) · [Inputs and histories](/home/user/data/research/column/exp_00072/001_six/evidence.json) · [Storage and CPU](/home/user/data/research/column/exp_00072/001_six/resources.json)

## Where the extra practice went

Try **Static, 7204, receiver 3**. Support starts with S1 and S2
in the first pair. That is the right pair. It makes just two errors
in the first 128 scenes. Six starts with S7, S10, S12 and S22 and
makes 69. Both select S1 and S2 at 128. Six learns the full table
in seven more scenes and makes just two further mistakes.

[Across all 128 receivers](/home/user/data/research/column/exp_00072/path.log),
the full bank allocated 276 histories each but checked just the
first 129 pairs in ID order, including the initial leader. Only 65
receivers ever checked the true pair before the first ranking.
Of 32,768 calls, **1,110** contributed votes to pairs that survived
that ranking. Only 289 of those calls were to the correct pair.

| Before or after the first ranking | Support | Six |
|---|---:|---:|
| True pair checked by 128 | 65 | 2 |
| Exact leader before ranking | 22 | 2 |
| Exact leader after ranking | 4 | 0 |
| True pair available after ranking | 37 | 37 |
| True pair with surviving votes | 18 | 0 |
| Exact leader by 256 | 37 | 37 |

An exact leader has the right pair and all four XOR votes, 0110.
The same receiver in two runs recovers the same target bit from
its guess and clean feedback. It can therefore rank senders
identically even when the two guesses differ.
**All seven revisions chose the same lists** under both starts for
each main comparison. None of the 37 correct pairs admitted at 128
had any prior votes under Six. [They took 6–26 more
scenes](/home/user/data/research/column/exp_00072/check-paths.log)
to become exact leaders and stay so through 256. Support took 0–28. Median times were
15 and 10 respectively.

## Matched comparisons

Each of eight receivers predicts XOR of two adjacent inputs on
an unknown ring among 24 independent fair bits. In **Changed** the
targets all move one place on the ring at scene 385. Each receiver
keeps one relevant input and needs a new partner. **Static** keeps
the original rules. **Hidden** uses an independent inaccessible
ring. No change signal, replay, probe feedback or noisy reports.
The open probes use 256 other fair scenes per layout.

- **Support** and **Senders** begin with all 276 pairs. **Six** and
  **SixReset** begin with the six pairs among four random senders
  per receiver. **Fixed** starts identically to Six and ignores
  all proposed revisions.
- Every scene checks the leader and the challenger with fewest
  lifetime checks. Lower pair ID breaks ties. The leader predicts
  before feedback. A tied or missing vote predicts zero. Both
  checked pairs learn from that receiver's correctness bit.
- At 128 select four senders. Rank each by absolute covariance
  with the recovered answer, weighted by group size and summed
  across the two possible majorities of the other 23 inputs.
  Reconsider every 128 scenes through 896. From 256 reserve both
  leader inputs if all patterns have been seen and a rule using
  both inputs still fits every report. Keep surviving votes and
  discard evicted histories before adding empty pairs.
- Senders and SixReset clear the counts used for ranking on the
  first mistake by a fully consistent, complete leader with at least
  32 checks. Count the current report once and leave all pair votes
  intact. All methods check for the same alarm.

The earlier cohort uses [C70](../00070-rule-reset/README.md)'s eight layouts.
The fresh cohort uses 7201–7208. Each cohort has 64 receivers. Each 128-scene
block contains 8,192 predictions. The visible tasks share the
same first 384 scenes. Initial forecasts of both compact revisions
match Fixed exactly through 128. Fresh starts paid 231 extra errors
in that first block, **2.82 percentage points**.

| Layouts | Method | 1–128 | 129–256 | 257–384 |
|---|---|---:|---:|---:|
| Earlier | Support | 3,884 | 2,487 | 1,198 |
| Earlier | Six | 3,952 | 2,552 | 1,174 |
| Earlier | Fixed | 3,952 | 3,960 | 3,944 |
| Fresh | Support | 3,821 | 3,447 | 2,081 |
| Fresh | Six | 4,052 | 3,386 | 2,095 |
| Fresh | Fixed | 4,052 | 4,098 | 4,132 |

## Did the compact starts meet the limits?

**Both comparisons passed in both cohorts.** The plan allowed one
percentage point more errors on each pooled score and at most one
fewer exact leader at either test. A single receiver guessing instead
of solving would cost about 0.78 points. The largest lifetime cost
was 185 errors per 65,536 on fresh Changed, or 0.28 points. Each
revised start also beat Fixed on lifetime, late, common strict and
final errors. These margins apply to cohort means. Individual layouts
can lose more.

Each cohort contributes 16,384 predictions over 385–640, 40,960 over
385–1,024, 65,536 lifetime and 16,384 on each frozen test. The first
test precedes the revision at 640. Test errors and exact leaders use
the current rule. Exact counts are out of 64.

### Static

| Layouts | Method | 385–640 | 385–1024 | Lifetime | Test 640 | Final | Exact 640 | Exact final |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Earlier | Support | 451 | 454 | 8,023 | 136 | 0 | 63 | 64 |
| Earlier | Six | 461 | 464 | 8,142 | 136 | 0 | 63 | 64 |
| Earlier | Fixed | 8,019 | 19,971 | 31,827 | 7,932 | 7,887 | 2 | 2 |
| Fresh | Support | 760 | 916 | 10,265 | 527 | 0 | 60 | 64 |
| Fresh | Six | 760 | 916 | 10,449 | 527 | 0 | 60 | 64 |
| Fresh | Fixed | 8,265 | 20,426 | 32,708 | 8,212 | 8,120 | 0 | 0 |

[C69](../00069-supported-pairs/README.md)'s earlier result of 63/64
at 640 held under Six. On fresh layouts both starts reached 60/64
there. All five remaining receivers solved the rule by 1,024.
No alarm fired. Senders duplicated Support and SixReset duplicated Six.

### Changed

| Layouts | Method | 385–640 | 385–1024 | Lifetime | Test 640 | Final | Exact 640 | Exact final |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Earlier | Support | 6,754 | 10,608 | 18,177 | 6,064 | 1,137 | 17 | 55 |
| Earlier | Six | 6,718 | 10,559 | 18,237 | 6,075 | 1,140 | 17 | 55 |
| Earlier | Senders | 6,685 | 9,717 | 17,286 | 5,698 | 654 | 19 | 59 |
| Earlier | SixReset | 6,649 | 9,668 | 17,346 | 5,709 | 657 | 19 | 59 |
| Earlier | Fixed | 8,125 | 20,234 | 32,090 | 8,108 | 8,118 | 1 | 1 |
| Fresh | Support | 6,574 | 10,679 | 20,028 | 6,181 | 901 | 16 | 57 |
| Fresh | Six | 6,591 | 10,687 | 20,220 | 6,168 | 901 | 16 | 57 |
| Fresh | Senders | 6,070 | 9,104 | 18,453 | 5,047 | 614 | 25 | 59 |
| Fresh | SixReset | 6,088 | 9,105 | 18,638 | 5,034 | 614 | 25 | 59 |
| Fresh | Fixed | 8,213 | 20,336 | 32,618 | 8,007 | 8,089 | 1 | 1 |

**Clearing sender counts still helped.** Against Six, SixReset
saved 2,473 live errors after the switch and 770 on the final test.
Seven receivers gained an exact solution and one lost it. The
live gain appeared on 13 of 16 layouts. At 6801, receiver 5, the
reset dropped S7. This repeated [C70's regression](../00070-rule-reset/README.md).
Six found the pair at 768 and made two more mistakes. SixReset
never found it and made 140 more mistakes after that decision.

### Which receivers could recover?

The five scene columns count lists containing both new inputs
after each revision, out of 64. Last counts exact final leaders.
Alarmed counts the subset of those leaders whose receiver had
raised an alarm.

| Layouts | Method | 384 | 512 | 640 | 768 | 896 | Last | Alarmed |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Earlier | Six | 6 | 17 | 33 | 45 | 55 | 55 | 41 |
| Earlier | SixReset | 6 | 19 | 37 | 51 | 59 | 59 | 45 |
| Fresh | Six | 12 | 16 | 29 | 44 | 57 | 57 | 31 |
| Fresh | SixReset | 12 | 25 | 35 | 53 | 59 | 59 | 33 |

Exactly 81 receivers entered the change with an exact old leader.
All 81 signaled between 385 and 392 under both revised starts.
Alarm times matched despite differing prior check counts in 28.
Of 47 silent receivers, 40 learned the new rule under either
compact method. Without an alarm there is no reset. At the last
revision all ten remaining SixReset failures lacked the new pair.

After the change, SixReset made **9,376** forecasts with the obsolete exact XOR,
down from 20,585 under Six. On the 41,102 predictions where the old and
new answers differed, errors fell from 15,704 to 11,706. At the end SixReset had zero
exact old leaders against five for Six, with 16,503 versus 15,861 old probe errors out of
32,768. This comparison measures acquisition after one change.

### Paired gains and losses

Each comparison is first method versus second. Saved and lost count
corrections and newly introduced errors. Live covers 385–1,024.
Strict compares errors on the same live inputs where both selected
votes had an untied majority. Demoted pairs can cast such votes.

| Task | Layouts | Comparison | Live saved / lost | Strict errors | Final saved / lost |
|---|---|---|---:|---:|---:|
| Static | Earlier | Six vs Support | 82 / 92 | 368 / 360 of 40,795 | 0 / 0 |
| Static | Fresh | Six vs Support | 0 / 0 | 758 / 758 of 40,655 | 0 / 0 |
| Changed | Earlier | SixReset vs Senders | 423 / 374 | 8,911 / 8,953 of 39,463 | 69 / 72 |
| Changed | Earlier | SixReset vs Six | 3,261 / 2,370 | 8,826 / 9,720 of 39,131 | 679 / 196 |
| Changed | Fresh | SixReset vs Senders | 299 / 300 | 8,375 / 8,386 of 39,505 | 0 / 0 |
| Changed | Fresh | SixReset vs Six | 2,956 / 1,374 | 8,332 / 9,861 of 39,208 | 370 / 83 |

Against Senders, SixReset corrected 722 live mistakes and introduced 674.
Its three additional final errors came from two unsolved receivers,
6802 receiver 4 and 6902 receiver 1. On all fresh layouts the two
starts gave identical final answers. In both main comparisons eight
layouts gained and eight lost on lifetime errors.

### Per-layout costs

Signed differences are compact minus full errors for **Static**
(Six minus Support) and **Changed** (SixReset minus Senders). Positive
means more mistakes. Live covers 385–1,024. The final two columns
show the effect of clearing sender counts as savings, Six minus
SixReset. Positive there means fewer mistakes under SixReset.

| Seed | Initial 128 | Static live | Static lifetime | Changed live | Changed lifetime | Changed final | Reset live saved | Reset final saved |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 6501 | −5 | 0 | 18 | −20 | −2 | 0 | 172 | 247 |
| 6502 | 66 | −2 | 77 | −18 | 61 | 0 | −202 | 0 |
| 6601 | 95 | 6 | 107 | −16 | 85 | 0 | 398 | 0 |
| 6602 | −7 | 0 | −4 | 0 | −4 | 0 | 137 | 113 |
| 6801 | 41 | 0 | 57 | 0 | 57 | 0 | −97 | −137 |
| 6802 | −42 | 6 | −51 | 2 | −55 | 2 | 232 | 0 |
| 6901 | −2 | 0 | −13 | 17 | 4 | 0 | 115 | 131 |
| 6902 | −78 | 0 | −72 | −14 | −86 | 1 | 136 | 129 |
| 7201 | 4 | 0 | −22 | −12 | −34 | 0 | −60 | 0 |
| 7202 | 96 | 0 | 104 | 0 | 104 | 0 | 341 | 0 |
| 7203 | −24 | 0 | −51 | 4 | −47 | 0 | 399 | 132 |
| 7204 | 117 | 0 | 115 | 0 | 115 | 0 | 107 | 28 |
| 7205 | −4 | 0 | 3 | 9 | 12 | 0 | 446 | 127 |
| 7206 | 58 | 0 | 73 | 0 | 73 | 0 | 159 | 0 |
| 7207 | −20 | 0 | −7 | 0 | −7 | 0 | 186 | 0 |
| 7208 | 4 | 0 | −31 | 0 | −31 | 0 | 4 | 0 |

## Controls

No alarm fired on Hidden or before the switch. All Hidden late
and final error rates stayed within two points of 50%. Reset
methods duplicated their corresponding controls. Each row covers
40,960 live and 16,384 final predictions.

| Layouts | Method | 385–1024 | Final |
|---|---|---:|---:|
| Earlier | Support | 20,538 | 8,144 |
| Earlier | Six | 20,411 | 8,174 |
| Earlier | Fixed | 20,506 | 8,221 |
| Fresh | Support | 20,288 | 8,230 |
| Fresh | Six | 20,284 | 8,190 |
| Fresh | Fixed | 20,494 | 8,168 |

Each diagnostic below covers 81,920 live answers across both
cohorts after 384. Flag every tied or unseen vote and every
demoted leader. Substituting the historical majority only on those
answers would have saved some mistakes and introduced others.
No substitution or abstention entered the scores.

| Task | Method | Tied or unseen | Flagged | Saved | Lost |
|---|---|---:|---:|---:|---:|
| Static | Support | 450 | 2,270 | 540 | 518 |
| Static | Six | 465 | 2,270 | 583 | 551 |
| Static | Fixed | 207 | 80,640 | 15,866 | 15,861 |
| Changed | Support | 2,491 | 37,571 | 8,899 | 9,145 |
| Changed | Six | 2,493 | 37,584 | 8,714 | 9,003 |
| Changed | Senders | 2,898 | 32,208 | 7,331 | 7,532 |
| Changed | SixReset | 2,903 | 32,221 | 7,180 | 7,431 |
| Changed | Fixed | 207 | 81,854 | 15,875 | 16,476 |
| Hidden | Support | 5,891 | 72,035 | 16,178 | 16,422 |
| Hidden | Six | 5,806 | 72,035 | 16,077 | 16,452 |
| Hidden | Fixed | 263 | 81,920 | 16,221 | 16,348 |

## Storage and calls

Each 1,024-scene run checks **16,384 pairs**, updates 172,032 sender
counts, ranks 56 lists and checks 48 later reservations. Fixed pays
for the same operations and discards the proposals. Per receiver
all methods store 192 sender counters through the revision at 896.
Across 48 runs per method, each full start checked for an alarm
108,468 times, each revised compact start 108,739 times and Fixed
194,286 times. Each reset method cleared 15,552 counters.

[Allocation accounting](../dev/six_start.py) counts live pair
objects from construction through deletion. A compact bank allocates
six directly. [Tests](../dev/test_six_start.py) check that evicted
histories and their priorities disappear. Across eight receivers the peak fell from 2,208 to
48, a **97.83%** reduction. Summing resident histories over scenes
gave 325,632 versus 49,152 per run, down 84.91%. Entrants can make
total allocations substantially larger than peak occupancy.

Bytes below cover all eight banks, with shared references counted
once per sample. Measure the reachable Python objects at startup,
with pending forecasts on the first and last scene of each block,
and just before and after revisions. Include pair votes, counts,
ages, reserves, priorities, demotion, leader ID, historical majority,
alarm flag, pending inputs, sender counters and container costs.
Created counts histories allocated over one run. CPU seconds total
48 runs including setup and trace collection, excluding size walks,
state digests, frozen tests and file writes.

| Method | Peak histories | Created | Sampled peak bytes | After 128 | After 896 | CPU seconds |
|---|---:|---:|---:|---:|---:|---:|
| Support | 2,208 | 2,329–2,424 | 1,775,476–1,780,124 | 94,380–96,900 | 44,141–46,249 | 29.60 |
| Six | 48 | 217–312 | 98,742–99,974 | 94,016–94,878 | 44,029–45,569 | 26.70 |
| Senders | 2,208 | 2,329–2,424 | 1,775,476–1,779,100 | 94,380–95,876 | 44,141–45,625 | 29.46 |
| SixReset | 48 | 217–312 | 98,238–100,058 | 94,016–94,622 | 44,029–45,177 | 26.76 |
| Fixed | 48 | 48 | 99,722–101,094 | 95,238–95,770 | 45,793–46,521 | 28.25 |

A shared immutable pair ID table occupies 18,376 bytes. Including
the reverse index used by the evaluator raises that to 34,736.
Charging both once still leaves at least **92.55%** lower sampled
peak storage. The measure excludes input streams, scratch work,
code and all evaluation logs. It describes learner state on this
Python build. It cannot bound process memory or predict latency.

## Reproduction and limits

CPU only, CPython 3.12.3. Plan `5f6432a8` preceded source
`c1af20d9`. Use the checksum-pinned C70 archive and two fresh
destinations. The closed exam stayed sealed.

```sh
make run verify OUT=/tmp/c72-first JOBS=16
make run verify OUT=/tmp/c72-second JOBS=12
make compare OUT=/tmp/c72-first REPEAT=/tmp/c72-second
```

[44 tests](/home/user/data/research/column/exp_00072/tests-after.log)
passed. Self-review by [independent ballot replay](../dev/check_six_start.py)
checked both full starts against C70 and rebuilt 3,932,160 calls,
1,966,080 live answers, 9,175,040 frozen answers and 256,236
allocations on [both](/home/user/data/research/column/exp_00072/verify.log)
[runs](/home/user/data/research/column/exp_00072/replay-verify.log).
[Evidence, summaries and viewer matched byte for byte](/home/user/data/research/column/exp_00072/compare.log).
CPU times vary. Sampled peaks differed by up to 2,240 bytes in
[12 of 240 runs](/home/user/data/research/column/exp_00072/check-paths.log).
[Instance dictionary sizes](/home/user/data/research/column/exp_00072/object-size.log)
shrank as workers created more banks. The worst relative saving
matched across repeats. [Offline Chromium checks](/home/user/data/research/column/exp_00072/browser.log)
verified embedded data and 3,840 receiver cards at each of three
widths. [Tables and further comparisons](/home/user/data/research/column/exp_00072/metrics.log).

The study covers full sender observations, clean feedback and
one synchronous change at a fixed time. Every learner
uses the same tie order. **Proposed next test** · Move only the
first ranking from 128 to 64. Measure whether earlier access saves
initial errors at the same number of rankings without causing
more losses before the next decision at 256.
