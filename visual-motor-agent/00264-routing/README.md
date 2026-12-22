# vm-00264 · What should the cortex send back?

**Complete · 2026-12-21.** Source `exp/vm-00264` · [Plan](../tasks/00279-routing.md) · [Circuit evidence and controller design](../notes/ordered-context.md) · [Diagnostic](../dev/routing_probe.py) · [Display](../dev/routing_display.py) · [Makefile](Makefile)

**Keep a short record of which features led to which other features, how long that took, and whether the last prediction was correct.** We can extract the earlier U → V map in every letter history from the existing frozen encoder. Using the same hard patch matches on Discs barely improves on copying. The representation needs a way to decline an unreliable match.

[Trace a cell through two histories](/home/user/data/research/visual-motor-agent/exp_00264/routing.html) · [Watch the forecasts](/home/user/data/research/visual-motor-agent/exp_00264/videos/forecast.mp4) · [Counts](/home/user/data/research/visual-motor-agent/exp_00264/summary.json)

## Why this comparison matters

The same image can require different predictions. In A the letters move right in reading order. In D each letter changes in place. The two histories in every pair end at the same image and at the same point in the seven-tick cycle. A router that sees only that image and its age must make the same routing decision for both. We ask what additional information is available *before* that final image appears.

This is a read-only investigation of the [vm-00263](../00263-fragments/README.md) seed 1 student after 48k D ticks. There was no learning, teacher, replacement predictor or intervention in the network. We used its existing open recordings 1001 and 3001–3003. The final test stayed closed. The two measurements below answer different questions.

## 1. What information is available in the history?

Collapse consecutive identical frames in the 24 observed frames. Call the last three runs U, V and W in time order. Split each into the 16 spatial patches used by vision. For each position j in V, store the index P[j] of the closest patch in U by squared distance. Check this map on the next visible change by comparing V[P[j]] with W[j]. W does not enter the match. As a direction check, exchange U and V when constructing the map. This is a test of the statistic, not evidence that the Transformer uses it.

| Visible sequence | Histories | Changed patches | Exact with U → V | Exact with V → U | Distinct forward maps |
| --- | ---: | ---: | ---: | ---: | ---: |
| A | 896 | 14,336 | 14,336 | 0 | 1 |
| D | 896 | 14,336 | 14,336 | 0 | 128 |
| Discs | 1,024 | 13,680 | 208 | 87 | 991 |

The 896 paired histories reuse 128 grids at seven ages. All 896 pairs differed in their maps. On all 13,349 cells with conflicting +7 answers, the two indices picked different sources in W and both sources contained the appropriate next letter. This is an information check using the labels only at scoring. **The student’s actual joint +7 score remains 85.99%.**

### How D can look like motion

Each grid contains exactly one of each letter. With substitution f, choosing i such that U[i] = V[j] implies V[i] = f(U[i]) = f(V[j]) = W[j]. One more substitution gives W[i] = f(W[j]). Consequently a rule about *which letter follows which* can be expressed as a lookup between positions on this particular grid. The map changes across grids. A has one common spatial map. One algorithm fits both cases without ever classifying the world. Repeated letters can make the source ambiguous. If a required letter is absent, an exact match is impossible.

### Is the correspondence available in the actual codes?

For U and V we used the latest intact four-frame clip from each run, with the same non-overlapping clip boundaries and the same 64-channel codes as in the original inference pass. A seven-frame run always contains at least one aligned four-frame clip. We compared 16 spatial vectors in each clip by squared distance. Every earlier pair was available, and the frozen-code and raw-pixel matches agreed on **28,672 of 28,672 positions** without ties. This says nothing about the newest mixed clip. At age zero W appears in just its last frame.

For Discs the most recent interval between visible changes is one tick in these histories. There is no corresponding stable clip pair. The raw match had 2,502 tied minima among the 13,680 changed destinations. Ties select the first source in row-major order. On those changed patches, squared error summed over pixels was 1,085,272,227 for forward matches, 1,100,336,508 for copying and 1,124,915,117 for reversed matches. The forward reduction was only **1.37%**. No entire W frame was reproduced exactly. This is a check on already observed changes, separate from the Discs food localization score. It argues for soft local motion and an option to withhold feedback when the match is poor.

## 2. When does the existing prediction become correct?

At age zero the current image just appeared. The next image is due at +7 and remains correct at +8. The student outputs both predictions in the same forward pass. It receives no additional frames or learning between them. We replayed inference, matched every archived +7 letter image, the stored full examples and all original paired counts, then scored the additional horizon using the project’s glyph reader.

| Age zero, same 1,907 conflicting cells | Both histories correct | Joint accuracy |
| --- | ---: | ---: |
| +7 | 94 | 4.93% |
| +8 | 976 | 51.18% |

Between outputs, 886 misses became hits and four hits became misses. This **46.25 percentage point** gain exceeded the planned ten-point threshold. At +7, errors copied W on 941 of 1,489 A misses and 964 of 1,608 D misses. The experiment [with opposing shifts](../00231-interleave/README.md) also saw a large gain at +8. Timing deserves a separate control. The result does not locate the cause in the encoder, forecast network or decoder, and +8 still missed nearly half the conflicts.

## Reproduce

From this directory use the project environments, the archived vm-00222 vision and vm-00263 outputs, and the original RTX 3090.

```sh
export OUT="$(mktemp -d)"
make test probe media
```

The input hashes are pinned in the diagnostic. The displayed example is the first age-zero grid, fixed before scoring. Its arrows or highlights illustrate the independently computed correspondence. They do not expose attention weights. The age-zero archive includes all eight outputs. Independent CPU calculations reproduced the code matches and rescored the archived GPU forecasts. A fresh CPU forward pass can change a few near-tied glyphs. Exact reproduction uses the original GPU configuration.

A clean export of `exp/vm-00264` passed 54 tests. The frozen analysis reproduced the scores, forecast archive, example, interactive display and video byte for byte.

## Next

First test whether an explicit age signal corrects timing by itself. Then test the [ordered state and bounded feedback](../notes/ordered-context.md) against direct conditioning on the same information. Include repeated features, unexpected switches and two different orders of the same earlier frames followed by an identical suffix. The original letter test does not hold the entire set of earlier frames constant. A second experiment would be needed to establish any protection against forgetting.
