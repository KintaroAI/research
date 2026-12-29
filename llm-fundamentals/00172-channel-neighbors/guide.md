# Cross with ordinary attention · F165 to F172

[Interactive results](/home/user/data/research/2026-12-29-channels/index.html) · [Portable copy](/home/user/data/research/2026-12-29-channels.zip) · [Projection code](../dev/channel_model.py)

**Use Dense 768 as the practical baseline for the next short experiment.**
Changing which channels meet helps. It saves time at a given width.
A smaller ordinary Transformer was the better use of time on this
workload. Across the eight studies we trained 34 models. The frozen
tests reuse those same weights.

## Which dimension gets cheaper?

Let D be model width and T be sequence length. Every model has
four layers, 64-wide attention heads, normalized queries and keys,
a fourfold feedforward expansion and ordinary full causal attention.
Each query can use every preceding byte within 512 bytes.
There is no Tree attention. Attention still costs O(T²D).

* Dense mixes all channels in the query/key/value projection, attention
  output, feedforward expansion and contraction. These four products
  cost 12TD² multiply-accumulates per layer.
* Butterfly pairs bundles of 64 channels and changes one pairing bit at
  a time. For D/64 a power of two it visits all log₂(D/64) pairing bits
  **inside each map**. The four products together cost
  128TD × [12 + 4(log₂(D/64) − 1)]. That is O(TD log D).
* Cycle spends one stage per map. Every map changes partners.
  With fixed group width P, the four products cost 12TDP.
  P is 128 for Cycle and 256 for Cycle256. This grows linearly
  with D at fixed depth. Covering arbitrary widths would need
  more stages for every bundle to reach all other bundles.
  Layer256 changes partners only between layers. Fixed repeats
  the same 128-channel groups. Normalization statistics and the
  tied byte readout are still shared.

## Which comparison changes the decision?

| Question | Finding | Evidence |
|---|---|---|
| Is crossing fast at equal width? | At 2,048, Cycle trained at 3.89× Dense throughput, Butterfly at 2.39×. At 256 neither won. | [F165](../00165-channel-cost/README.md) |
| Does changing partners help? | Cycle beat Fixed by 0.061–0.144 bits per byte with identical starts. All grouped readers in this test missed the 0.05 Dense tolerance. | [F166](../00166-channel-stories/README.md) |
| Could we narrow Dense instead? | At similar size, Dense 512 beat Cycle 2,048 in 68 versus 191 seconds. Compact Dense won all seven joint comparisons. | [F167](../00167-channel-budget/README.md) |
| Do they remember an earlier name? | Cycle 2,048 lost two of 116 stories relative to Dense on each start. One interval reached −10.34 points. The ten-point test was inconclusive. | [F168](../00168-channel-names/README.md) |
| More neighbors or more stages? | At 1,024 and 12.86M weights, Cycle256 beat Butterfly on speed and loss twice. The two starts disagreed on the preferred partner schedule. | [F169](../00169-channel-groups/README.md) |
| Does this transfer to unseen spellings? | Cycle got 205 and 196 of 225 pairs. Dense 512 got 216 and 221. The primary within-Cycle transfer test remained inconclusive. | [F170](../00170-channel-transfer/README.md) |
| Is generating one more byte faster? | Cycle took 0.239 ms per cached step versus 0.660 for Dense at 2,048. Both caches took 16 MiB. | [F171](../00171-channel-latency/README.md) |
| What happens at similar loss? | Dense 768 beat Cycle256 in all 16 cached rounds, trained faster and used 6 MiB of KV. Cycle256 had 9.8% fewer weights. | [F172](README.md) |

Training used 20,000 steps, four sequences per step, 40.96 million
target bytes per fit and two starts. Compare times within the same
device. The 1,024-wide training group used a 3090 and the 2,048-wide
group used a 4090. Compact controls ran on the paired device.
Inference used one 4090, batch one, 511 prefix bytes, a single
cached input byte and CUDA graphs. These are open TinyStories probes
and a fixed schedule. Two starts cannot resolve small differences.
The name test compares two complete spellings and cannot measure
spontaneous generation.

## A small follow-up

Hold the residual stream and attention at 768 channels. Change only the
feedforward expansion and contraction, which account for eight of
the twelve dense projection terms. Six 128-channel bundles require an
explicit pairing table because six is not a power of two. Test three
256-wide groups with a fixed assignment versus rotating disjoint
pairs, starting from identical weights. Compare to Dense 768 and
a narrower dense parameter control. Keep both inference operations
and the spelling check. Stop if the smaller Dense control already
wins on cost and held-out loss without losing the target skill.
