# Choosing when to learn

**December 21–22, 2026 · [vm-00277](../00277-persistence/README.md) through [vm-00316](README.md)**

A model that can reliably pick the right predictor can still train it on the wrong examples. Our best result came from **pausing weight updates for 31 ticks after the proposed destination of an update changes**. The model continues observing and routing. A further change restarts the pause. Skipped examples are discarded.

[Watch the switches, pauses and predictions](/home/user/data/research/visual-motor-agent/exp_00316/videos/forecast.mp4) · [First recording and random control](../00315-steady/README.md) · [Second recording](README.md) · [Experiment index](../README.md#progress)

## What the learner had to do

A shifts a board of letters. D replaces each letter according to a fixed substitution. Discs shows moving objects. A and D can show the same board and require different next boards, so a single picture is ambiguous. The learner has to use what happened recently. These are visual rules. No language model or Shakespeare text is involved here.

The final comparison starts from [vm-00241](../00241-discs/README.md) with A and motion already learned. It adds D while continuing to see all three worlds. The vision model stays frozen. One Transformer shares 2,683,392 fixed weights across three slots. Each can change 15,808 values and has its own optimizer state. The learner receives neither world labels nor switch times. There is no experience replay.

From tick 38 onward it has a completed training example of 24 input frames and eight observed targets. A frozen copy of the initial predictor tests familiarity. A visual key helps decide which slot should learn. During evaluation the model picks one forecast from a 24-frame history by visual similarity. The forecasts never see their future targets.

## The two comparisons

We asked for 60% joint, 80% D and 45% Discs food at the same time. Joint requires **both** forecasts to be correct seven ticks ahead wherever A and D disagree. Food measures whether a predicted target lands within two pixels eight ticks ahead. All figures below are percentages on the same open evaluation set.

| Training recording | Updates | Joint at 24k | D at 24k | Food at 24k | Joint at 48k | D at 48k | Food at 48k |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 324 | Every tick | 75.63 | 78.00 | 60.50 | 76.16 | 77.69 | 58.50 |
| 324 | Random skips, equal counts | 80.01 | 82.34 | 59.77 | 78.79 | 80.56 | 58.59 |
| 324 | **Pause on switch** | **83.91** | **86.47** | **60.30** | **85.59** | **88.05** | **58.64** |
| 321 | Every tick | 64.59 | 66.71 | 59.18 | 67.58 | 69.27 | 57.96 |
| 321 | **Pause on switch** | **83.70** | **86.19** | **58.69** | **85.12** | **87.58** | **58.69** |

The pause passed at 24k, 36k and 48k on both recordings. So did random skipping on the one where we tested it. The pause beat random skipping by **5.24 points on mean D** across those readings, with the same update count in each slot and interval. It also lagged behind learning every tick on both recordings at 6k. On the second it still lagged at 12k.

## Evidence behind the rule

| Question | What changed our view |
| --- | --- |
| Can one switching rule handle stable and rapid periods? | [Adaptive waiting](../00277-persistence/README.md) helped in stable periods and hurt during rapid changes. [Trying a challenger temporarily](../00278-provisional/README.md) helped on short isolated bursts. The advantage vanished with longer bursts. |
| Can we remove the artificial cue? | With [two frozen predictors](../00279-suffix/README.md), prediction errors on already observed frames identified the intended one on all 1,792 letter histories. [In actual A/D reversals](../00282-crossing/README.md), one observed win beat more cautious switches in all six settings. |
| Will several predictors preserve knowledge? | [Adding a third copy](../00281-third-copy/README.md) still left joint accuracy at 1.44% after A. In a [longer comparison with private weights](../00295-packed/README.md), 469 misplaced A updates cut the D slot from 89.66% to 8.64%. It stayed low for 226k ticks. A single D episode restored 88.93%, hiding the damage at the end. |
| Can the system start with empty routing slots? | [Delaying commitment of a new visual center](../00309-entry/README.md) produced only seven wrong assignments per 42,693 single-world windows. [Training every tick](../00310-ongoing/README.md) still missed the D target. A correct destination is only part of the decision. |
| Why pause? | A 32-frame window can contain two different rules. [Excluding those windows using the true changes](../00314-selective/README.md) raised D at 48k to 89.22%. The pause uses the learner's own choices. It excluded about 90% of mixed examples and all wrongly routed single-world examples on both recordings. |
| Does display speed matter? | In [a frozen routing test](../00313-drift/README.md), resampling observations to the familiar rhythm for both the familiarity probe and the visual key reduced wrong single-world assignments from 13,305 to seven. The resulting router began eight correct assignments in a row within 31 ticks at every switch across three rotations of one recording. Learning at variable speeds remains untested here. |

## What is still open

Both streams began with A and were used during development. The two runs establish a repeatable improvement on these streams. The closed exam stayed sealed. The pause can cost an entire short visit if the router changes again before 32 choices agree. This is a finite three-slot memory with substantial prior training and a separate frozen familiarity probe.

**Next test for forgetting.** Keep the pause fixed on a fresh recording. After learning D, leave it out for an extended stretch of A and motion. Test before the first update back on D. A drop only under visual lookup would implicate retrieval. A drop even with the correct slot forced would show damage to the skill.

**Next test for prediction quality.** On the second recording, D at 48k was 17.97% when the current board had just appeared and 99.19% at the other six ages combined. Report both numbers when testing the encoder or timing. [A timing correction](../00284-midpoint/README.md) previously solved the familiar schedule with frozen specialists and failed to transfer to other speeds.
