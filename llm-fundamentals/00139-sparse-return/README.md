# F00139 · Can a dormant reader help on the very first return?

**Complete · 28 December 2026** · Source `exp/00139` (`92ea82ef`) · [Plan](../tasks/00127-sparse-return.md) · [Training and dispatch](../dev/sparse_return.py) · [Reproduce](Makefile)

**The specialist still knew what to do. Both cheaper ways of
reaching it failed the first-return test on one of two seeds.**
Before any new Shakespeare update, the quiet reader predicted
the continuation better than its partner on **95 of 96** fresh
passages. Even in the 78 episodes where it had received no
updates since the checkpoint, it won 77 times.

Inviting that reader on surprise cut measured forecast time by
about 52% on the mixed stream. Two missed calls cost enough to
exceed the allowed loss. Always trying both readers and keeping
the prefix winner saved about 54% of the time but lost more on
the first return. Both passed all later and ordinary loss tests.

[Inspect every episode](/home/user/data/research/llm-fundamentals/exp_00139/001_return/comparison.html) · [Scores](/home/user/data/research/llm-fundamentals/exp_00139/001_return/summary.json) · [Error breakdown](/home/user/data/research/llm-fundamentals/exp_00139/details.log)

## First use before learning

Each [F135](../00135-live-arrivals/README.md) pair had just
trained on 4,124 stories. One reader got only 5–15 updates.
Keep both weights, optimizer states and clocks. Identify the
busy reader from the last 1,024 training wins, then fix its
invitation cutoff at its mean prefix loss plus one sample
standard deviation over those same passages.

Each of twelve pairs starts eight separate 320-passage
episodes. In each, compare two continuations. Both start with
the same 64 stories. One continues with stories. In the other,
one random position in each following block of 32 replaces a
story with Shakespeare. A coin assigns the mixed stream to
one of two file names. No source, schedule or condition enters
a decision. Histories match up to the first replacement, which
comes after 64–95 more stories. No training replay.

[Build the streams](../dev/return_text.py) from 30,720 GPT-3.5
TinyStories excerpts in shard 16 and 768 Gutenberg Shakespeare
excerpts. Normalize to lowercase letters and spaces. No two
selected passages share a 48-byte span. None shares one with
the F128 pretraining, live or open probe material or the F133
streams that supplied F135. The closed exam stayed sealed.

[Score](../dev/return_score.py) the last 96 of 128 predictions
per passage, in bits per character, before each update.
Use [F138](../00138-invite-release/README.md)'s rules.

- **Always** mixes both readers from equal shares, then adjusts
  the shares by the probability each gave the observed character.
- **Prefix** tries both for 32 targets and keeps the better one.
- **Invite** tries the busy reader first. Above the cutoff,
  run the quiet reader through the prefix too. Mix until the
  prefix winner leads by eight bits on the continuation. Both
  predict the crossing character. Otherwise the busy reader
  finishes an uninvited passage alone.

The three policies share the same learning history. After
prediction, both readers supply training losses on all 128
targets. The better one gets the only AdamW update, rate
0.0001, norm clip one. Ties go to reader zero. The quiet
reader earned **768/768** Shakespeare updates and just
61/23,808 updates on ordinary stories in the mixed stream
after the opening. Episode 71 illustrates the distinction.
It won the full passage while its partner won the suffix.

## Where the two shortcuts failed

Loss with Always and **extra** loss with each alternative.
The allowed increase was 0.03 per row for each starting seed.
Each seed pools six related pairs, 48 first returns, 336 later
returns, 11,904 mixed-stream stories and 12,288 plain stories.

| Seed | Passage | Always | Prefix Δ | Invite Δ | Busy alone Δ | Quiet alone Δ |
|---|---|---:|---:|---:|---:|---:|
| 2702 | First | 2.48577 | **+0.05641** | **+0.03349** | +0.64190 | −0.00551 |
| 2702 | Returns 2–8 | 2.51417 | +0.00581 | +0.01868 | +0.68647 | −0.01039 |
| 2702 | Other stories | 1.69775 | +0.01331 | −0.00754 | −0.00988 | +0.52892 |
| 2702 | Plain | 1.69860 | +0.01228 | −0.00753 | −0.00990 | +0.54045 |
| 2703 | First | 2.49561 | +0.01959 | −0.00003 | +0.71660 | −0.01040 |
| 2703 | Returns 2–8 | 2.52211 | +0.01257 | +0.02902 | +0.70895 | −0.00996 |
| 2703 | Other stories | 1.68700 | +0.01545 | −0.00727 | −0.00993 | +0.52561 |
| 2703 | Plain | 1.68709 | +0.01471 | −0.00734 | −0.00997 | +0.53774 |

**Invite called on 94/96 first returns.** The two omissions
both came on seed 2702. For episode 01 the prefix cost 2.17402,
below the 2.22236 cutoff. On episode 50 it cost 2.04633,
below 2.20713. Finishing alone lost 1.02970 and 0.57867 extra.
Together these contributed +0.03351 across 48 first returns.
The 46 invited passages contributed −0.00002. Pooling both
seeds would hide the failure at +0.01673. Omitting one fitted
pair at a time moves the 2702 gap between +0.01445 and
+0.04019. The decision is sensitive to rare events.

**Prefix made a different mistake.** Ten first returns cost
over 0.03 extra individually. On nine of those, Invite kept
both through the last character. On episode 50 both rules
trusted the busy reader. On later returns Invite missed 23
of 672 calls. Later passages have different content, so the
change in average loss cannot isolate the effect of practice.

As a paired check, compare just the 23,808 identical ordinary
story positions. Relative to the plain history, mean loss
changed by −0.00007 with Always, +0.00063 with Prefix and
−0.00004 with Invite. This measures a short period with eight
replacements per episode.

## How much work did access save?

Mean milliseconds per passage on an AMD EPYC 7702P. Each
worker used one pinned CPU, 32 workers concurrently. Time
the actual FP32 [cached forecast](../dev/agreement_stream.py),
including prefix catch-up, on one independent random position
per block and additionally on the first replacement and matched
story. Rotate method order for three rounds. The last two rows
are separate measurements outside the stream averages.

| Sample | Always | Prefix | Invite | Repeat Always | Repeat Prefix | Repeat Invite |
|---|---:|---:|---:|---:|---:|---:|
| Mixed | 197.04 | 89.83 | 94.89 | 196.86 | 89.87 | 94.96 |
| Plain | 196.38 | 89.74 | 93.98 | 197.05 | 89.84 | 94.02 |
| First return | 196.29 | 89.48 | 115.71 | 196.55 | 89.25 | 115.58 |
| Matched story | 196.04 | 89.45 | 93.45 | 195.80 | 89.21 | 93.34 |

Both rules cleared the 10% time and 35% forecast saving
requirements. Prefix saved 37.50% of forecasts. Invite saved
45.29% on mixed and 45.82% on plain. Prefix was faster in
both runs. A prefix is processed together while each additional
shared suffix character requires another sequential step.

Each run also paid for **61,440 training steps** at 256
target forecasts per step, averaging 25.53 and 25.62 ms.
Training processes known targets in parallel. Only prediction
was timed with selective access. Both sets of 562,176 weights
plus two Adam moments take 13,492,224 bytes total, plus
counters, caches and other state. No storage saving.

## Decision and checks

Keep Always as the quality reference. Next test a second
opportunity to invite after 32 more characters, charging
catch-up and keeping every already-issued prediction.
The busy reader's next 32 targets cost 2.73621 and 3.73641
on the two missed passages. This observation motivated the
proposal. Use fresh data before claiming a benefit.

The [plan](../tasks/00127-sparse-return.md) at `fab85e47`
preceded implementation. Both runs used identical training
code from `08938dd8`. Run `make run score page verify OUT=/tmp/return-a`
and repeat in another fresh directory. Then run
`make compare OUT=/tmp/return-a REPEAT=/tmp/return-b`.
Use the archived F101, F128, F133 and F135 inputs.
The first draw of every pair also saves both final checkpoints.

The [independent auditor](../dev/verify_sparse_return.py)
recovered the inputs and all decisions, checked the openings
in double precision and verified 24 final states. The full
loss traces support every policy on identical histories.
On 5,184 sampled continuations with actual selective execution
all decisions matched. The largest per-target discrepancy was below
0.0000542 nats, within 0.0003. The [repeat](/home/user/data/research/llm-fundamentals/exp_00139/compare.log)
matched deterministic outputs. The [diagnostic script](../dev/return_detail.py)
adds the matched story comparison and sensitivity checks.
All 44 final Python tests and the shared CUDA suites passed.

[First audit](/home/user/data/research/llm-fundamentals/exp_00139/full.log) · [Repeat audit](/home/user/data/research/llm-fundamentals/exp_00139/repeat-verified.log) · [Browser checks](/home/user/data/research/llm-fundamentals/exp_00139/browser.log) · [Source hashes](/home/user/data/research/llm-fundamentals/exp_00139/source.sha256) · [Result hashes](/home/user/data/research/llm-fundamentals/exp_00139/results.sha256)
