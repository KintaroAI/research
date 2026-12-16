# Which changes helped in both worlds?

Each comparison uses the same model change and training budget in two worlds. We trained a fresh network in each world and measured how often it located the target within two pixels. The one [joint experiment](../00170-two-worlds/README.md) tests whether the same weights can forecast both worlds.

## Changes in position accuracy

Numbers are **percentage points** relative to the named reference. Positive values favor the first method. Each column averages two training seeds, four exam recordings and the six comparison checkpoints for each experiment. Bold values cleared the planned threshold in either direction, at least three points on both seeds in the same three or more exams. A dagger (†) means at least one of the six checks that left out a checkpoint changed the decision. Plain numbers are unresolved.

| Question and reports | Method minus reference | Food +8 | Ball +8 | Food +16 | Ball +16 |
|---|---|---:|---:|---:|---:|
| Length · [Discs](../00161-forecast-length/README.md) / [Court](../00171-court-length/README.md) | Four minus Eight | +1.23 | +1.72 | +1.04 | -2.31 |
|  | Sixteen minus Eight | -9.62 | **-45.11** | -9.60 | **-47.51** |
| Refinement · [Discs](../00162-iterative-refinement/README.md) / [Court](../00172-court-refinement/README.md) | Two minus Eight | -1.90 | +2.29 | -1.12 | +2.27 |
|  | Quad minus Eight | +0.03 | **+12.68** | +0.06 | **+14.50** |
|  | Quad minus QuadFirst | **+22.03** | +0.41 | **+12.98** | -0.35 |
| Second decoder · [Discs](../00163-second-decoder/README.md) / [Court](../00173-court-decoder/README.md) | Change minus Eight | -0.03 | +5.56 | -0.37 | +7.52 |
|  | Repeat minus Eight | +1.01 | -21.78 | +0.67 | -20.17† |
|  | Change minus Repeat | -1.04 | +27.34 | -1.04 | +27.69 |
| Pretraining · [Discs](../00164-pretrain/README.md) / [Court](../00174-court-pretrain/README.md) | Adapt minus Eight | +0.11 | -31.06 | -0.57 | -22.19 |
|  | Freeze minus Eight | **-17.52** | **-72.86** | **-8.74**† | **-55.96** |
|  | Adapt minus Freeze | **+17.63** | +41.80 | +8.17 | +33.77 |
| Feedback · [Discs](../00165-progressive/README.md) / [Court](../00175-court-feedback/README.md) | Ramp minus Single | -0.87 | +0.90 | -0.74 | +3.14 |
|  | Always minus Single | **-11.02** | **-5.27** | **-9.08**† | -3.64† |
|  | Ramp minus Always | **+10.15** | **+6.17** | **+8.34**† | +6.77† |
| Grid · [Discs](../00166-spatial-compression/README.md) / [Court](../00176-court-grid/README.md) | Coarse minus Eight | **-42.72** | **-44.77** | **-17.68** | **-36.94** |
|  | Fine minus Eight | -4.85 | +3.16 | -3.15 | -1.55 |
| Inputs · [Discs](../00167-input-regularization/README.md) / [Court](../00177-court-regularization/README.md) | Mask minus Eight | **+5.24** | **+12.05** | **+4.72** | **+16.06** |
|  | Jitter minus Eight | +0.71 | -21.18 | +0.14 | -14.48 |
| Memory · [Discs](../00168-persistent-tokens/README.md) / [Court](../00178-court-memory/README.md) | Carry minus Single | -1.28 | **-10.57**† | -2.12 | -9.45† |
|  | Recent minus Single | -1.98 | **-14.75** | -2.35 | **-16.51** |
|  | Carry minus Recent | +0.70 | +4.19 | +0.23 | +7.06 |

Eight predicts eight frames per pass from 24 observed frames. It trains for 60k world ticks. Single uses the same approach with checkpoints through 120k ticks. Both feed back their own predicted grids during evaluation. Each trained model receives the same number of world ticks as its reference. Training and inference costs vary.

Quad trains the same transformer to predict an eight-frame block in four passes. QuadFirst uses those weights and stops after one pass on each block. The comparison with Eight changes the training as well. The comparison with QuadFirst isolates the extra calls at inference.

The memory rows show ordinary forecasts with no gap. The [separate memory test](../00178-court-memory/README.md#comparing-the-worlds) asks what remains eight ticks after 32 missing frames. Its primary comparison uses Recent as the reference.

## The same architecture on different scenes

The baseline predicts a 64 × 64 grey image at each tick. The horizons below count from the last observation. A missing detection counts as a miss. We evaluate two food discs at every start and only whole, active balls. The paddle is tracked separately. The objects and backgrounds differ, so compare each change with its own reference in the table above.

| Position within two pixels, 35k–60k (%) | +8 | +16 | +32 | +64 | +100 |
|---|---:|---:|---:|---:|---:|
| [Food discs](../00161-forecast-length/README.md) | 60.3 | 19.9 | 2.5 | 0.4 | 0.3 |
| [Ball](../00171-court-length/README.md) | 72.9 | 56.0 | 27.5 | 7.5 | 3.2 |
| [Paddle](../00171-court-length/README.md) | 98.2 | 94.2 | 75.3 | 38.2 | 21.2 |

For a visual comparison, open `~/data/research/visual-motor-agent/exp_00171/videos/eight_worlds.mp4`. Each row shows the real scene and both training seeds at 60k. Outlines mark true locations. The examples come from recording 3001 and the two worlds use different scenes.

The reports include the secondary comparisons, per-seed checks, model settings and reproduction commands. These are exploratory results from two training seeds. The final exam remains closed.
