# Research lab

The [research plan](REUSABLE_PREDICTORS.md#where-to-resume) sets the long-term
goal. The [queue](research_lab/queue.json) ranks the next comparisons. Each
entry identifies a decision, the evidence behind it, a prerequisite and a
reason to stop. The [toolbox](TOOLBOX.md) holds reusable results and failures.

```sh
./lab                         # ranked proposals
./lab queue fresh-reentry     # one hypothesis, controls, stop condition and evidence
./lab page                    # refresh ~/data/research/lab/index.html
./lab check                   # offline tests and queue links
./lab benchmark --seed 123    # small open fixture, no datasets needed
./lab vision                  # regression on saved V450 and V451 summaries
```

The queue and benchmark use Python 3.10+ and the standard library. Archived
runs use the topic's Python environment and data. `./lab run --help` lists
registered comparisons. Only F142 is registered so far. Proposals stay
inert until a person or agent implements and runs an authorized plan.

For text memory, [the associative suite](MEMORY_EVAL.md) provides a chronological
runner, open controls and four pinned public retrieval adaptations. Run
`./memory-eval check` before using the [F611 baseline](llm-fundamentals/00611-associative-memory/README.md).
Use `--system oracle` with enough room for every required record to qualify the reader.

## Before spending the budget

Write down **the cheapest observation that could invalidate the experiment**.
An upstream failure can make every downstream comparison uninterpretable.
Keep the pilot separate from the main result. Recheck if the task, data
distribution, checkpoint, representation, alignment, readout or scoring changes.

1. **Check the input path.** Give the system a correct answer through the
   exact interfaces under test. Recover all task-relevant information in
   each required subgroup. For retention, establish that the old skill
   was acquired and reachable before measuring loss.
2. **Check the task and controls.** Show that a competent baseline can
   succeed, that the shortcut or damaged control can fail, and that the
   learner gets enough evidence. Count eligible events before interpreting
   a rate. An empty stratum or low power warrants a narrower claim or a new
   design. Keep test labels out of the learner.
3. **Check measurement.** Use known answers, perturb a critical object,
   swap a cue or disable a path. Confirm that the score responds. Inspect
   representative failures as well as means. Include refusals, extra work
   and storage. Record margins and subgroup sample floors in advance.
4. **Stop on a failed prerequisite.** Record a blocked setup, identify
   the failing stage and repair it under an appropriate plan. A damaged
   input cannot establish a limit of the predictor. Do not silently
   relax the gate or fund a long sweep on the same setup.
5. **Run the smallest decisive comparison.** Score before learning and
   again after practice. Keep failures and replications. Verify independently,
   confirm on fresh data before adoption and apply the
   [completion checklist](AGENTS.md#complete-a-research-iteration).

### The cursor example

On the [V450](visual-motor-agent/00450-paired-vision/README.md) open probe,
all 23,040 command lights survived. The shifted result alone was correct
1,440 times. **Zero** shifted command/result pairs kept both boards.
[V451](visual-motor-agent/00451-paired-vision-tuning/README.md) recovered
1,440/1,440 in each alignment after vision tuning. Even then
[V452](visual-motor-agent/00452-paired-moves/README.md) predicted all five
outcomes on only 27/288 mazes. Test perception and prediction separately.

`./lab vision` recomputes those first two verdicts from saved counts and
succeeds only if the bad setup fails and the good one passes. To qualify
a single candidate against the **same open probe**, run the topic's
[paired-frame test](visual-motor-agent/dev/pairedvision.py) and independent
[checker](visual-motor-agent/dev/pairedvision_verify.py) on the exact
checkpoint first. Supply its expected SHA-256 independently.

```sh
./lab vision --summary "$summary" --vision-sha256 "$expected"
```

The historical floor was 99% exact pairs per alignment. The lab extends
that floor to movement, blocked attempts, missed clicks and each command
separately. This is a proposed safeguard. The fixed counts belong to this
288-maze probe. The summary checker validates identities and counts. It
cannot inspect pixels or certify new layouts. For longer predictions
also test whole clips, resets, overlaps, repeated frames, shifted temporal
packing and readout drift. [V457](visual-motor-agent/00457-wan-middle/README.md)
passed forced cursor selection at 192 pixels but only 121/180 complete clips.
Use a new probe if the distribution changes. Keep the closed exam sealed.

## Give an agent an objective

Specify the decision, success metric, budgets, allowed work and exclusions.
For example, “Use two hours and at most two comparisons to test first-return
quality. Use open CPU probes only. Stop at the first verified success, a
failed prerequisite or the budget. Report negative findings.” Keep the
researcher who owns the decision responsible for the entire comparison.
Use independent reviewers for a concrete risk such as leakage or scoring.

```sh
./lab start returns --minutes 120 --limit 2 --items fresh-reentry small-backup \
  --objective "Keep new and old skills accessible under irregular arrivals" \
  --success "Both seeds clear the planned quality, recovery and compute gates"
./lab status returns
```

This opens a **ledger**. The agent owns design, execution and interpretation.
It creates no background job and grants no permission. Campaigns live in
`~/data/research/lab/NAME/state.json`. Use `--home DIR` before a subcommand
to change the location. A campaign takes a snapshot of its ordered scope,
allows one active study and records outcomes, revisions, checks and budgets.
For long campaigns a suggested time split is 60% main, 20% exploration,
10% integration and 10% infrastructure. Status shows time from admission
through disposition. The overall wall clock also includes preparation.
A short campaign can spend its full budget resolving one uncertainty.

### Admit one proposal

After authorization, commit a numbered topic plan and a JSON specification
following [this example](research_lab/example-spec.json). Replace the example
identifiers and limits. Use `sha256sum` on the actual plan. Identify the
exact checkpoint, stream, scorer and grouping in `setup`. The input, control
and measurement lists must each contain checks. Specify one requirement
per essential subgroup. For the paired cursor probe add `"codec":"paired-v450"`
and `"vision"` with the planned checkpoint hash. For a different visual
task use `"codec":"custom"` and task-specific input groups.

Run only the prerequisite probes. Have their scorer emit an evidence JSON
with `spec_sha256` from the committed specification and `observations`
containing one object per required cell with `metric`, `group`, `value` and
`count`. For paired vision include `vision_summary`, a path relative to the
evidence file. Store raw logs and exact commands beside it. Reproduce the
measurements independently when a missing control could alter the decision.
The ledger checks the submitted values against the committed rules. It
cannot judge whether the probes or thresholds themselves were well chosen.

```sh
./lab admit returns fresh-reentry --spec "$spec" --evidence "$evidence"
# Only after admission, run the authorized comparison within the remaining time.
./lab finish returns fresh-reentry progress --finding "$finding" --report "$report"
./lab status returns
```

`progress` and `negative` permit the next scoped item after review.
`success`, `blocked`, two consecutive `inconclusive` findings, exhausted
scope or either budget close admission. A measured failure closes the
campaign as blocked. Missing files and malformed records fail admission
and can be corrected. Never issue a new campaign to bypass a stop.
On interruption inspect the ledger and the job's own logs before resuming.
Record a stop and a handoff even after time expires. The ledger cannot
terminate external jobs. Enforce their remaining wall time in the runner.

## Reproduce or extend the software

* [Benchmark](research_lab/BENCHMARK.md) compares causal predictors on
  identical streams with delayed returns and unseen combinations. Implement
  `predict` and `learn` independently. `./lab benchmark --json` includes
  stream identity, timing, work and serialized state size. These are
  software checks on nonconflicting mappings.
* [F142](llm-fundamentals/00142-reentry/README.md) is a real comparison.
  `./lab run reentry --minutes 10 --out "$new_directory"` checks both
  archives, runs tests, verifies each replay independently, compares all
  scores and writes an offline viewer. The runner enforces the subprocess
  deadline, logs interruptions and refuses to overwrite outputs.
* For another fixed-route test reuse the [trace adapter](llm-fundamentals/dev/reader_trials.py),
  [pair scorer](research_lab/pairs.py) and [viewer](llm-fundamentals/dev/reader_page.py).
  [The policy and decision](llm-fundamentals/dev/reentry.py) are small.
  Update labels, verifier and prerequisites for the new claim. A change to
  routes, learning, timing or observations needs a suitable live experiment.
  For additional runners register reviewed Python code calling named stages.
  Never execute commands supplied by a queue entry.

After every study refresh the queue if priorities changed. Link the report
and the next falsifiable question in [Where to resume](REUSABLE_PREDICTORS.md#where-to-resume).
