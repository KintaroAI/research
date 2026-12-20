# vm-00211 · Can competing experts correct a frozen predictor?

**Complete · 2026-12-20.** Source `exp/vm-00211` · [Task 00226](../tasks/00226-correction.md) · [Model](../dev/correction_model.py) · [Evaluation](../dev/correction_eval.py) · [Tables](../dev/correction_tables.py) · [Retention](../dev/correction_retention.py) · [Makefile](Makefile)

**The choice of experts mattered much more than the improvement they delivered.** On unfamiliar combinations of shade and motion, the corrected model placed **17.63%** of individual squares correctly 16 frames ahead. The frozen predictor alone achieved **15.80%**. Sending the same pairs of experts to other locations dropped the score to **5.35%**. Both seeds benefited from corrections, but only one gained the two points we asked for. Both easily cleared that threshold against shuffling.

**Accuracy on the first task held up under heavy replay.** Its examples disappeared from the live stream after 20k ticks. They still appeared in more than 98% of later updates. Earlier knowledge could be useful even if the model never develops obvious specialists. We need a separate test to learn how much it retains when old footage actually stops.

## What the experts contributed

These are percentages of eligible targets at +16. The last two columns are percentage point differences computed before rounding. Each row averages the same six late saves. Shuffled also averages four draws. Dense always uses the original frozen 60k model.

| Training seed | Corrected | Dense | Shuffled | Gain over Dense | Gain over shuffled |
|---|---:|---:|---:|---:|---:|
| 1 | 17.11 | 16.39 | 7.33 | 0.72 | 9.79 |
| 2 | 18.15 | 15.21 | 3.38 | 2.93 | 14.77 |

Of all eligible targets at +16 in seed 1, 4.28% were correct only with corrections and 3.56% only with Dense. In seed 2 these shares were 6.88% and 3.95%. Against shuffling, the corresponding shares were 12.20% and 2.41% in seed 1, then 16.44% and 1.67% in seed 2. The incremental skill over Dense is smaller than the damage from a mismatched correction.

![Correction gains at six checkpoints and accuracy with normal, shuffled and disabled corrections](images/curves.png)

| Seed and comparison at +16, points | 35k | 40k | 45k | 50k | 55k | 60k |
|---|---:|---:|---:|---:|---:|---:|
| 1 over Dense | 0.53 | 0.74 | 0.64 | 0.55 | 0.88 | 1.01 |
| 2 over Dense | 2.76 | 2.56 | 2.50 | 2.95 | 2.78 | 4.05 |
| 1 over shuffled | 8.57 | 9.30 | 9.96 | 9.96 | 10.40 | 10.52 |
| 2 over shuffled | 14.39 | 14.34 | 14.07 | 14.86 | 14.74 | 16.20 |

Averaging the saves separately for each shuffle, the gains were 9.79, 9.91, 9.71 and 9.73 points in seed 1 and 14.49, 14.95, 14.81 and 14.82 in seed 2. Leaving out one save at a time kept the gain over Dense at 0.67–0.76 and 2.71–3.02 points respectively. These checks describe two training runs. Repeated measurements on the same scenes and weights provide limited evidence about other seeds.

### Timing and difficult cases

| Seed and forecast | +8 | +16 | +32 | All three +8 | All three +16 | All three +32 | Crossing +16 | Nearby +16 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 corrected | 55.88 | 17.11 | 2.97 | 20.09 | 0.24 | 0.00 | 18.42 | 12.51 |
| 1 Dense | 53.81 | 16.39 | 2.87 | 17.69 | 0.34 | 0.00 | 18.18 | 11.97 |
| 1 shuffled | 39.01 | 7.33 | 0.73 | 8.43 | 0.06 | 0.00 | 7.71 | 4.95 |
| 2 corrected | 59.69 | 18.15 | 2.96 | 24.94 | 0.97 | 0.02 | 23.31 | 12.32 |
| 2 Dense | 55.85 | 15.21 | 1.95 | 21.03 | 0.54 | 0.00 | 20.60 | 9.95 |
| 2 shuffled | 21.56 | 3.38 | 0.43 | 2.27 | 0.01 | 0.00 | 3.80 | 2.21 |

At +8, before any forecast feeds back, corrections gained 2.06 and 3.85 points over Dense. Shuffling already hurt at this horizon. The model still rarely placed all three objects correctly by +16. Gains for a crossing or nearby object varied substantially between seeds.

### Did it forget?

We added this check in response to the owner's question during training, before scoring. The training world shows three squares that bounce, orbit or follow a curved path. Each assignment pairs the three motions with three shades. Fresh training frames use assignment 0 for 20k ticks, then alternate between 1 and 2 every 500 ticks. The table gives +16 individual accuracy (%) on independent recordings of those **seen** assignments. The main test uses three unseen combinations of familiar shade–motion pairings. All nine individual pairings occur during training.

| Seed and assignment | Frozen Dense | Corrected at 20k | Late mean | Final 60k |
|---|---:|---:|---:|---:|
| 1 · first | 14.33 | 16.69 | 16.11 | 16.43 |
| 1 · later 1 | 15.78 | 16.11 | 16.51 | 16.77 |
| 1 · later 2 | 17.29 | 17.22 | 18.19 | 18.21 |
| 2 · first | 14.40 | 16.30 | 16.42 | 16.63 |
| 2 · later 1 | 16.11 | 17.36 | 18.78 | 21.04 |
| 2 · later 2 | 14.66 | 17.62 | 18.08 | 19.14 |

In the live corrected model, the first assignment changed by **−0.58 and +0.12 points** from the switch to the late mean. Both stayed within two points, and performance on both later assignments rose on average. Disabling the corrections always restores the original Dense forecasts by construction. That guarantee applies only to the base.

After the switch, each seed had 37,520 updates. The first assignment supplied 144,057 and 144,059 of the 262,640 replay slots, or 54.85%. Counting the latest windows too, about **48% of all examples** still came from that first task. At least one appeared in 36,908 and 36,948 updates (98.37% and 98.48%). Dense had already trained on all three assignments, and all three share the same motion laws. Stable scores here leave open both the effect of removing replay and the harder question of switching to a different world.

A follow-up [count of matched targets](../dev/correction_overlap.py) shows what the averages conceal. Of the 1,521 eligible targets pooled across the four recordings, seed 1 hit 254 at the switch. At 60k it kept 209, lost 45 and picked up 41. Seed 2 hit 248 at the switch, kept 183, lost 65 and picked up 70. Looking only at the switch hits that Dense missed, **49 of 80 and 56 of 104** remained correct at 60k. This is turnover among individual forecasts. A threshold crossing on a single target does not establish that the model lost a skill.

## Method

1. **Give experts a residual to learn.** Start from each matching [vm-00207](../00207-composite/README.md) Dense checkpoint at 60k. Freeze all 4,113,348 parameters, including the encoder and decoder. For each of 16 spatial locations, concatenate the last observed 64-channel code with the two predicted codes. A linear gate selects two of twenty experts. Each maps 192 inputs through a 192-wide GELU hidden layer to 128 changes, one for each channel of the two forecast codes. Add their softmax-weighted average to Dense's forecast. Zero output projections initially reproduce Dense. Only the bank and gate learn, with 1,236,500 parameters between them. The two-of-twenty limit applies to the local bank. The full shared predictor still runs.
2. **Train on prediction errors.** Repeat the original 60k frames and replay indices for each seed. Each 500-frame episode starts fresh. From frame 32 onward each tick has one AdamW step at 0.0003 with zero weight decay, on the newest 32 frames and seven uniform draws with replacement from valid windows seen so far, including the newest. No window crosses a reset. A window gives 24 observations and eight targets. Minimize code MSE plus pixel MSE through the frozen decoder and a load penalty with coefficient 0.0001. Prediction gradients adjust the selected experts and their softmax weights. The load term uses all gate probabilities. No future truth enters routing. We saved nine checkpoints and checked every frozen tensor at each one.
3. **Measure assignment at fixed workload.** Predict four eight-frame blocks, feeding back corrected latent codes. Replay the recorded normal schedule once unchanged. Then use [vm-00210](../00210-shuffle/README.md)'s random cycles to move ranked pairs among locations in each block and clip, using the first four priority grids. Here all 16 locations participate and one pair serves both future codes. The destination keeps its two rank weights. This preserves every expert's dispatch count, although its total mixing weight can change. Each shuffled forecast uses its own latent history. The reference schedule conveys information from earlier normal forecasts. No true future enters either path.
4. **Score.** Use 128 regular starts on each of recordings 1001 and 3001–3003, each under assignments 3–5 for the main comparison. Average equally over recordings, assignments and checkpoints 35k through 60k in 5k steps. The [detector](../dev/composite_score.py) reads only forecast pixels. A target must be at least half visible. A hit requires the right shade within two pixels of the true center. Missing detections count as misses. Joint accuracy requires all three eligible and correct. Crossing requires that the center changed tiles at the last four-frame transition, fully visible and alone in its tile at both ends. Nearby requires two fully visible centers at most 16 pixels apart, each alone in its tile at the last observation. The final recording stayed closed.

The unordered pair changed on 97.54% and 96.67% of routed positions. The first expert received 67.45% and 65.82% of the weight on average. The entropy of dispatch frequencies, exponentiated and averaged over saves, corresponded to 16.87 and 17.29 equally used experts. The busiest expert took 20.52% and 14.53% of dispatches. Strong sensitivity to the chosen pair could reflect local appearance, position or coordination with the gate. It does not identify a specialist for each law of motion. The comparison with Dense includes extra parameters and a second pass over the footage. A shared correction could also exploit those advantages.

## Watch the intervention

[72-second video](/home/user/data/research/visual-motor-agent/exp_00211/videos/correction.mp4) · [Renderer](../dev/correction_media.py)

The nine examples use the same observed crossings as vm-00208, selected without reading the predictions. They show seed 1 at 60k on recording 1001, assignment 3, shuffle 0. The yellow tile stays at the last observed center. Teal indicates which tile supplied its shuffled pair. For the first eight frames below, the bouncing square's tile uses experts 0 and 4. Shuffling substitutes 9 and 4 with the same 72% and 28% weights.

![A fixed location, its selected experts and the supplier of its shuffled pair, followed by forecasts at three horizons](images/correction.png)

## Reproduction and verification

From this directory with the project environments installed, use a fresh local output folder and the unchanged vm-00207 archive. The original run used PyTorch 2.14.1+cu130, seed 1 on an RTX 3090 and seed 2 on an RTX 4090, in PCI order. All forecasts used the 4090. Device changes may affect exact replay.

```bash
export PREVIOUS="$HOME/data/research/visual-motor-agent/exp_00207"
export OUT="$(mktemp -d)"
make regression
make -j2 parity
make -j2 run
make score
make retention
make overlap
make tables
make check
make media
make verify
```

For a single card use `make -j1` and set `CARD1=0 CARD2=0 EVALCARD=0`. Each new checkpoint stores only the correction weights and a hash of its required Dense checkpoint. The archived outputs, logs, checksums, figures and video are in `~/data/research/visual-motor-agent/exp_00211/`.

All 206 tests passed. Grouped operations and derivatives matched their reference and 11 captured updates matched eager execution exactly on each GPU. Each run completed 56,280 steps. Identity replay matched all 32 frames on 18,432 forecasts. Disabling corrections reproduced the archived Dense pixels at all scored horizons and on the saved movies. The [audit](../dev/correction_check.py) reread 331,776 scored images and verified 73,728 shuffled schedules. A separate recount checked the +16 retention results on 21,504 corrected and 3,072 Dense images and regenerated the replay indices.

A clean export of `exp/vm-00211` matched the recorded source and configuration hashes, passed all 206 tests and repeated the checks on both GPUs. From the saved weights it reproduced the scored forecasts, routes, retention readings and movie sources. The two summaries, both figures and the video matched byte for byte. The two full training runs were not repeated.

## Next

Test the same corrections with **only the newest window**, one update per eligible tick. Use the exact original stream through 60k to isolate removing the seven historical draws at equal update count. Then keep the first assignment absent and extend the later stream with fresh episodes through 480k. At 480k, 960 episodes × 469 windows equals the original 450,240 window presentations. The longer life uses eight times as many optimizer steps and a different mix of footage. Report both checkpoints separately. Adjacent windows still share 31 frames.

Measure acquisition on the first task before interpreting retention, then test it with learning off at regular intervals alongside the later tasks. Include the original frozen score. A correction that never learns or merely falls back to Dense cannot demonstrate preservation of a new skill. A separate comparison with one shared correction of the same active width could test whether competition itself improves retention.
