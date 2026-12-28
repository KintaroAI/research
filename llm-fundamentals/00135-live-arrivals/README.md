# F00135 · Did a late split cost the new skill?

**Complete · 28 December 2026** · Source `exp/00135` (`c2856b84`) · [Plan](../tasks/00123-live-arrivals.md) · [Runner](../dev/live_arrivals.py) · [Reproduce](Makefile)

**Eight of twelve passed the full test. All twelve passed
every learning and cost comparison.** Four splits missed
the 128-passage deadline. Even on those four, the pair kept
its new skill through another 4,124 stories. Across all
trials Shakespeare loss rose by an average of **0.00854
bits per character** for automatic splitting, 0.00796 for
a permanent pair and 0.39958 for a single learner.

The price was an extra 0.01342–0.02701 on the final story
test versus one learner, plus two forecasts after activation.
The Shakespeare specialist received only 5–15 updates during
the return. It still mattered. On the final Shakespeare test,
using the busy reader alone would have cost 0.669–0.724 extra.

[Compare the 12 trajectories](/home/user/data/research/llm-fundamentals/exp_00135/001_arrivals/comparison.html) · [Scores](/home/user/data/research/llm-fundamentals/exp_00135/001_arrivals/summary.json) · [Measured ranges](/home/user/data/research/llm-fundamentals/exp_00135/metrics.log)

## Let the decision affect training

[F133](../00133-quiet-stories/README.md) only recorded
alarms. Here use [F131 Twice](../00131-twice/README.md)
on every mixed stream, including those that gave it
little evidence. The plan preceded inspection of those
alarms. We knew the arrival counts, including the one
trial with just one new passage in the first 128.

Use [F128](../00128-first-shakespeare/README.md)'s
story-only readers after 32,768 passages, seed 2702 in
even trials and 2703 in odd trials. Resume from the same
weights and moments in each trial of a given seed. Train
4,068 more stories, then mix in 2,048 Shakespeare passages
over 8,192 updates at increasing density and finish with
4,124 stories. Ordinary excerpts are disjoint across trials.
The Shakespeare excerpts recur in different orders.

- **Single** continues alone. **Permanent** duplicates the
  starting state before the first passage.
- **Twice** keeps a backup every 64 passages. A passage
  counts if loss on the first 32 and last 96 predictions
  each exceeds its own preceding 256-passage mean by more
  than three sample standard deviations. Two such events
  within 128 activate the last backup on the next passage.
- Whenever two readers are available, both forecast all
  128 targets. Start the scored 96-character suffix at
  equal shares and reweight by each character's probability
  after observing it. Give the one AdamW update to the
  lower-loss reader on all 128, first on ties. Rate 0.0001,
  norm clip 1. No task identifiers, replay, boundary hints
  or test feedback. The closed exam stayed sealed.

## Results by trial

Delay counts passages from mixture onset, age the updates
since the last backup. The next two counts are updates to
the backup on Shakespeare and on returning stories.
Switches count changes of update recipient. Each Δ is final
minus mix-end Shakespeare loss, lower is better. Story
price is final Twice minus Single on stories. Losses use
506 open passages per source in bits per character.

| Trial | Delay | Age | Backup S | Backup return | Switches | Single Δ | Permanent Δ | Twice Δ | Story price |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 00 | 47 | 19 | 2,013 | 7 | 3,724 | +0.41919 | -0.01548 | -0.01852 | +0.02003 |
| 01 | 142 | 50 | 46 | 4,118 | 3,637 | +0.41619 | +0.01192 | +0.00747 | +0.02347 |
| 02 | 141 | 49 | 27 | 4,116 | 3,687 | +0.38920 | +0.01285 | +0.00167 | +0.01909 |
| 03 | 106 | 14 | 9 | 4,114 | 3,655 | +0.36558 | +0.01550 | +0.01760 | +0.01556 |
| 04 | 196 | 40 | 14 | 4,117 | 3,501 | +0.40287 | -0.00787 | -0.00255 | +0.01522 |
| 05 | 71 | 43 | 2,000 | 12 | 3,642 | +0.40494 | +0.00419 | +0.00685 | +0.01470 |
| 06 | 113 | 21 | 2,009 | 5 | 3,796 | +0.40599 | +0.00537 | +0.00468 | +0.02701 |
| 07 | 76 | 48 | 18 | 4,109 | 3,579 | +0.38743 | +0.02306 | +0.02641 | +0.01841 |
| 08 | 138 | 46 | 11 | 4,109 | 3,725 | +0.38080 | +0.02699 | +0.02134 | +0.02072 |
| 09 | 30 | 2 | 2,024 | 10 | 3,546 | +0.40256 | +0.01278 | +0.02151 | +0.01876 |
| 10 | 15 | 51 | 27 | 4,111 | 3,843 | +0.39601 | -0.00397 | +0.01642 | +0.02141 |
| 11 | 119 | 27 | 2,005 | 5 | 3,568 | +0.42419 | +0.01024 | -0.00035 | +0.01342 |

**Late decisions.** Trials 01, 02, 04 and 08 failed on
time alone. None of the F133 controls fired. The latest
decision, 196, had a slight improvement through return.
The largest loss, 0.02641, came after a timely decision.
The schedules changed both timing and material. These
observations cannot isolate a causal effect of waiting.
One unusual ordinary story helped trigger trial 05.

**Roles.** A backup only two updates behind became the
Shakespeare reader on trial 09. Across all twelve the backup
took this role five times and the current reader seven.
One reader received 2,000–2,039 of the 2,048 Shakespeare
updates in every trial. That reader also learned 876–1,251
of the 6,144 mixed stories. At the final checkpoint it
always had the lower individual Shakespeare loss and
the higher individual story loss. The comparison to
using only its partner above is a descriptive readout of
these recorded forecasts. It does not test retraining
after deleting a reader or an actual rare return.

**Performance.** Twice improved Shakespeare by 0.64133–0.71248
from before mixing to mix end. It finished 0.45329–0.51446
ahead of Single on Shakespeare. It beat Permanent on live
Shakespeare, mixed stories, overall mixture and return
in every trial. Single did better on returning stories
by 0.01292–0.01557. The [full criteria](../tasks/00123-live-arrivals.md)
use a 0.03 margin on gains and losses. All twelve met
them apart from the four timing failures.

**Cost.** Each trial and arm made 16,384 updates. Twice
used 64–67 snapshots, 3,827–4,008 checks and 3,648,512–3,671,680
live target forecasts. This was 12.46–13.01% fewer than
Permanent's 4,194,304 and 73.97–75.08% more than Single's
2,097,152. Only eight qualify under the complete rule.
Two sets of weights and moments cost 13,492,224 bytes even
while waiting. Six offline tests added 1,295,360 forecast
targets per Twice run, versus 777,216 for Single and
1,554,432 for Permanent. The two starting models each
cost another 4,194,304 pretraining targets.

## What remains open

The twelve streams share two starts, one literary corpus
and the same tests. This is a two-style character prediction
task with a substantial distribution change. There is no
third style, deletion or self-generated text evaluation.
Compare sparse unannounced returns after identical intervals
of ordinary stories. Measure the first prediction before
relearning and charge dormant storage separately.

## Reproduce

The [plan](../tasks/00123-live-arrivals.md) `d753a681` and
[training code](../dev/live_arrivals.py) `af3386be` preceded
fitting. During training we corrected two assumptions in
the [auditor](../dev/verify_arrivals.py) at `c2856b84`.
The common checkpoints are 4,068, 12,260 and 16,384.
Only F133 saved 4,196. The earlier auditor takes 12,288
source labels while still scoring the entire return to
16,384. A new test checks all 4,124 return positions.
Training, scoring and criteria were unchanged. CPU jobs
were paused and resumed during other runs.

With F128 and F133 available, run
`make run page verify OUT=/tmp/arrivals-a`. Repeat with
the reproduced inputs as `PRIOR` and `PAIRS`, then
`make compare OUT=/tmp/arrivals-a REPEAT=/tmp/arrivals-b`.
Run [arrivals_results.py](../dev/arrivals_results.py) on either summary.json for
the table and ranges.

[Independent checks](/home/user/data/research/llm-fundamentals/exp_00135/full.log)
matched all Single forecasts and the 36 common checkpoints
to F133, reconstructed both-copy choices, clocks, gates and
costs, and sampled forecasts in double precision.
[The repeat](/home/user/data/research/llm-fundamentals/exp_00135/compare.log)
matched all 36 fits, including the viewer. The 20 original
tests passed before training and [21 tests](/home/user/data/research/llm-fundamentals/exp_00135/tests-after.log)
passed after the audit fix and after the repeat.
[Chromium](/home/user/data/research/llm-fundamentals/exp_00135/browser.log)
checked 24 views at six widths.

[Initial hashes](/home/user/data/research/llm-fundamentals/exp_00135/training.sha256) · [Updated hashes](/home/user/data/research/llm-fundamentals/exp_00135/source.sha256) · [Result hashes](/home/user/data/research/llm-fundamentals/exp_00135/results.sha256)
