# F396 · A frozen writer can teach a moving decoder to read old messages

**Practice passed. Fixed missed the longer ordering target.**
[Plan](../tasks/00384-subword-stableforecast.md)
· [Checks](../tasks/00384-subword-stableforecast.json)
· [Training](../dev/subword_stableforecast.py)
· [Loss](../dev/stableforecast_loss.py)
· [Tests](../dev/test_subword_stableforecast.py)
· [CPU recount](../dev/audit396.py)
· Source `d7683fb6` · [Verified scores](/home/user/data/research/llm-fundamentals/exp_00396/001_stableforecast/verified.json)

**A decoder that practiced reading the original writer recovered
1,920 of 2,048 old messages exactly.** Training only for current
reconstruction and two-scale forecasts recovered zero. We did
not rehearse the archived examples. Each extra exercise used the
same current text with the original writer supplying its root.
Forecasts still ordered four touching 32-subword pieces correctly
50.38% of the time, up from 49.01% in the live control.

## One update to the format

Start with [F354 Split](../00354-subword-relative/README.md) and
its slowly updated teacher. Use the exact training schedule from
[F373](../00373-subword-scales/README.md), including 196,608
windows and 12,288 optimizer updates. Practice copying 64-subword
inputs with eight random replacements. Separately use clean text
to predict adjacent fragments in the teacher's representation,
sharing the same prediction heads across 16 and 32 subwords.

* **Both** is the saved F373 continuation with both objectives.
* **Practice** adds 0.25 times the token cross entropy of the live
  reader on a second root from the original, frozen tree. For
  this exercise only the root crosses to the live reader.
* **Fixed** freezes the entire tree, including the reader, and
  trains only the forecast components. The moving teacher still
  follows the same update rule.

All three are evaluated on identical records. Read the original
bytes through the current decoder, then write and read the same
text anew. The 1,870 originally intact messages are the reference
for losses and repairs. A repair fixes an originally wrong read.

| Training | Old exact / 2,048 | Lost | Repaired | Old subwords | Fresh exact | Fresh subwords |
|---|---:|---:|---:|---:|---:|---:|
| Both | 0 | 1,870 | 0 | 25.00% | 1,881 | 99.85% |
| Practice | **1,920** | 26 | 76 | 99.88% | **1,900** | 99.87% |
| Fixed | 1,870 | 0 | 0 | 99.84% | 1,870 | 99.84% |

Practice retained **1,844 of the 1,870** previously correct
records. Its higher total masks real losses. Fixed is the only
arm that guarantees identical reads. Both shows why measuring
only fresh writes can hide severe archive damage.

## What happened to forecasts

Each column scores the exact order of all four fragments in
8,192 open examples. The predictor sees their stored vectors.
The gap panels hide 16 intervening subwords at each join. Random
order averages 4.17%.

| Training | Touching 16 | Touching 32 | Gap 16, short pieces | Gap 16, long pieces |
|---|---:|---:|---:|---:|
| Both | 62.83% | 49.01% | 7.23% | 11.67% |
| Practice | **62.93%** | **50.38%** | 6.64% | 10.28% |
| Fixed | 59.27% | 38.16% | 6.42% | 10.10% |

On touching fragments Practice minus Both was +0.10 percentage
points [−0.37, 0.56] for short pieces and +1.37 [0.78, 1.97] for
long pieces. Relative to Fixed the gains were +3.66 [2.86, 4.47]
and +12.22 [11.17, 13.31]. Fixed missed both the 40% long-piece
floor and the five-point tolerance against Both. The tradeoff
appeared on gapped pieces. Practice lost 0.59 and 1.39 points
relative to Both. All intervals use paired resampling of stories.

## Limits and reproduction

A 1,024-byte root for 64 subwords exceeds 112 bytes of packed
14-bit IDs. This is a test of message compatibility. The extra
writer, forward pass and possible effect on clipping are part of
Practice. Its training took 939 seconds, versus 256 for Fixed,
with other GPU jobs sharing some of the time. A single update
on the same kind of text leaves open whether replacing a snapshot
will break older records. [F403](../00403-subword-generations/README.md)
tests that case.

Follow the F373 setup and supply its verified outputs. Use a
fresh `OUT` for `make test preflight`, then `make run verify`
after admission. Setup checks both past and current bytes,
objectives, gradients and all four forecast arrays. Verification
reopens each trained checkpoint and repeats inference. The CPU
audit recounts lost and repaired messages, scores orders and
checks the saved loss components, intervals and decisions.
