# F00036 · Freeze a slow copy on the first alarm

**Complete · 2026-12-27** · [Plan](../tasks/00023-average-on-alarm.md) · [Code](../dev/average_alarm.py) · [Tests](../dev/test_average_alarm.py) · [Makefile](Makefile)

**Both signals passed.** The moving average slightly outperformed a single model
saved at the known switch on every primary comparison. The uncertainty-adjusted
signal won the tie-break because it stayed quiet on both story-only changes.

[Try the averaging slider](/home/user/data/research/llm-fundamentals/exp_00036/comparison.html) · [Scores](/home/user/data/research/llm-fundamentals/exp_00036/summary.json)

## The one change

[F00035](../00035-memory-alarm/README.md) kept periodic snapshots. Here a second copy
starts at the same random initialization and moves about 2.14% toward the current
weights after every optimizer update. It stops after the update that crosses the alarm
threshold. Its half-life is 32 updates, so three new batches contribute about 6.3% of
the parameter mixture. This fraction does not measure knowledge lost. The live model
continues without a teacher loss, a replay buffer or any input from the copy.

## Mixed prediction after both blocks

S is normalized Shakespeare, G and H are the GPT-4 and GPT-3.5 story subsets. Each
block had 2,048 updates with 2,048 next-byte targets per update. We combined next-byte
probabilities on two held-out streams with typical visits of 512 bytes, using the
same causal filter as [F00034](../00034-blocks/README.md). Each cost is the **largest**
extra bits per byte on either source and either starting order relative to a mixture
with a snapshot taken exactly at the change. A negative value favors the tested copy.

| Stream | Signal | New updates at alarm | Periodic cost | Moving average cost |
|---|---|---:|---:|---:|
| S → G | Error | 2 | +0.03544 | −0.00207 |
| S → G | Error less entropy | 3 | +0.03544 | −0.00212 |
| G → S | Both | 1 | −0.00002 | −0.00226 |
| G → H | Both | — | +0.11768 | +0.11768 |
| H → G | Error | 3 | +0.01266 | −0.00697 |
| H → G | Error less entropy | — | +0.07940 | +0.07940 |

The limit was +0.03 on the Shakespeare changes, within eight updates, with no
alerts across three uninterrupted controls. No alert means the final model alone
predicted. The two story-only switches are diagnostics. The adjusted signal's
silence there has a measurable cost even though the old individual probes improved.
On S → G the adjusted mixture scored 2.1864 and 2.1890 overall, compared with
2.5874 and 2.5917 for the final network alone.

## Limits and verification

One seed, a known experimental schedule and one opportunity to save. No source ID
or actual switch time entered the alarm. Test-time evaluation pays for two full
forward passes. These results do not establish that a returning source will keep its
own memory or that averaging alone recovers old skills in the live learner. A fair
next check should force a choice between two useful copies when the source returns.

Run `make test run verify page OUT=/tmp/average36` with the F00033–35 archives.
All 21 tests passed. We replayed the deterministic training computation only through
the last required crossing in each of the three affected directions. Every scalar
reading and shared model digest agreed. We checked each saved tensor against an
independent double-precision recurrence, rescanned all seven full scalar logs,
reused the unchanged final models and reloaded the saved copies to repeat all scores.
