# Task 00171 — Isolate temporal compression under joint training

Approved 2026-12-15 for [vm-00157](../00157-one-frame-joint/README.md). The owner accepted
the one-frame joint control in [vm-00156](../00156-video-prediction/README.md).

## Question

The forecast improved when it trained both the encoder and decoder of four-frame clips.
What happens if the model gets a separate grid for every frame and learns the same way?

| Frames per grid | Reconstruction trains the codec | Reconstruction and future pixels train the codec |
|---|---|---|
| One | BW from vm-00154 | Frame joint, new |
| Four | Clip from vm-00156 | Clip joint from vm-00156 |

## Procedure

Run only Frame joint (`Frame_s1`, `Frame_s2`). Reuse the other three cells and their
per-disc readings. Match BW's one transformer, 24 observed and eight predicted frames,
16 tokens per grid, 32-frame windows, batch of eight, wide time and position embeddings,
`configs/W1_discs.json`, and `env.renew=500`. Use the existing `latent_wm.py` with
`--clip 1 --joint 1`. The code error trains only the transformer. The future pixel error
trains it, the decoder and the past encoder. No noise, refinement, moves or extra training seeds.

Train 60,000 ticks per seed, seed 1 on the 4090 and seed 2 on the 3090, as in vm-00156.
Save every 5,000 ticks. Verify starting weights against BW, check that both runs see the
same worlds as their references, and keep the raw outputs under `exp_00157/`.

## Reading set before training

Score the same 256 starts per exam after 64 real ticks, then predict 16 unobserved ticks.
Use the working exam (1001) and spares 3001, 3002 and 3003. Leave the final exam closed.
Check recorded frame hashes. Average the six 35k–60k checkpoints separately for each
training seed and exam. Give both seed values and the checkpoint series.

1. **Primary, compression under joint training.** Compare Clip joint minus Frame joint
   on the fraction of food discs found within two pixels at tick 8.
2. **Training at one frame per grid.** Compare Frame joint minus BW at tick 8.
3. Repeat at tick 16 for continuation. Use the same rule for each comparison. Ahead
   requires at least three percentage points on both seeds on at least three of the four
   exams. Behind uses the reversed rule. Otherwise the result is unresolved.

Also show both old contrasts so the effect of each change can be read at both settings.
Describe the difference between the two joint-training gains without making a statistical
claim from two seeds. Recount with the project reader, inspect the centre rule and drop
each checkpoint in turn. Show missing discs, painted area, poison, straight paths and
turns, next-frame skill and the full 16-tick curves. Check the last-frame reconstruction
control and matched opposite paths. The single-frame model starts by holding its last
reconstruction still. Record actual time and memory, with the GPU sharing conditions
explicit. The main comparison holds training experience fixed. Render the same example
worlds as vm-00156, with the report PNGs in Git and the movie in the data folder.
