# vm-00204 · Can an unused group learn a new world?

**Complete · 2026-12-20.** Source `exp/vm-00204` · [Task 00219](../tasks/00219-recruit.md) · [Trainer](../dev/recruit.py) · [Model](../dev/recruit_model.py) · [Makefile](Makefile)

**Neither automatic rule recruited the spare group.** Plain competition gave C zero updates. Hunger gave it 16,795 updates in seed 1 and 11,719 in seed 2. After the guarantees ended, C won just 6 of 3,938 new single-world Orbit windows in seed 1 and 7 of 3,938 in seed 2. Under Hunger, B, originally assigned to Discs, won almost every single-world example in all three worlds.

**A useful forecast can come from the wrong group.** Hunger reached 28.42% on the Orbit square in seed 1. Using B alone gave the same score. Using C alone gave 0%. In seed 2 Hunger scored 18.70%, just 0.49 percentage points ahead of Plain. The planned test required a three-point gain in each seed as well as recruitment.

**The starting models were weak.** Even with labels, neither seed could locate the Breakout ball at +16 after 240k ticks. In each seed A produced exactly the same +16 image for all 1,024 Breakout inputs. We can tell which group received updates and which won. This pilot cannot tell us how well the rule protects two *competent* specialists.

## Forecasts 16 ticks ahead

Percent of visible targets within two pixels. Average the last two checkpoints (334k and 340k). Changes are percentage points from the common 240k checkpoint and from each branch at 244k, just before Orbit. The last column is the first measured tick at which the active predictor reached 20% on the square.

| Run | Ball | Food | Square | Ball Δ240 | Food Δ240 | Ball Δ244 | Food Δ244 | First square ≥20% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Plain 1 | 0.00 | 0.00 | 0.00 | +0.00 | +0.00 | +0.00 | +0.00 | Never |
| Hunger 1 | 7.08 | 10.52 | 28.42 | +7.08 | +10.52 | +7.08 | +10.52 | 316000 |
| Known 1 | 0.00 | 0.00 | 0.10 | +0.00 | +0.00 | +0.00 | +0.00 | Never |
| Plain 2 | 0.00 | 26.42 | 18.21 | +0.00 | +2.78 | +0.00 | -0.15 | Never |
| Hunger 2 | 5.25 | 26.66 | 18.70 | +5.25 | +3.03 | +5.25 | -1.22 | Never |
| Known 2 | 0.00 | 27.86 | 7.62 | +0.00 | +4.22 | +0.00 | +1.64 | Never |

Only Hunger 1 cleared the square threshold at any measured checkpoint. No C path alone cleared it, even with labels. The Known controls scored 0.10% and 7.62% on the square in the final comparison. No run reached 20% on the ball. The one old skill already above its threshold at 240k was food in seed 2 (23.63%). All three continuations kept it.

![Accuracy in the three worlds at each checkpoint, split by seed and training rule](images/forecasts.png)

The 48-second comparison video is at `~/data/research/visual-motor-agent/exp_00204/videos/recruit.mp4`. It shows seed 1 at 340k alongside the actual continuation. All three rules see the same history. This is the seed with the largest improvement under Hunger.

## What happened to C?

The left bars show which path forecast the recent observations most accurately before learning. The right bars show which path received the update. Labels override competition for Known. A guarantee can override it for Hunger. The final two visits to each world have no guarantees.

![Raw winners and actual assignments across visits, with new and replayed examples at the end](images/assignments.png)

- **Plain.** C received none of the 800,000 examples per continuation, including replay and windows that crossed a switch. A kept Breakout and B took both Discs and Orbit.
- **Hunger.** In seed 1, C won 1,527 of 1,969 new single-world examples on the first Orbit visit, then just six on the next visit. In seed 2 it won five on the first visit. On later visits it won at most 13 in either seed. In seed 2, B already won 1,483 of 1,969 new Breakout windows **before Orbit appeared**. The new world alone cannot explain the shift.
- **Known.** The labels always picked the designated group. Looking at the raw errors instead, C first won 95% of new Orbit windows on visit 2 in seed 1 and visit 8 in seed 2. In the final 12k ticks, the worst of the six raw win rates in each seed was 98.25% and 98.76% respectively. Predicting the recent eight frames better than the other groups was compatible with very weak +16 object forecasts.

No permutation of the three roles passed the recruitment threshold for either automatic rule. In the final 12k ticks, B won at least 98.83% on **each** world and example type under Hunger. For both automatic rules the final assignments equal the raw winners.

### A turn to learn can occur in a familiar world

Hunger intervened on 1,100 and 1,107 new examples during the 4,000 old-world ticks before Orbit. A visit lasts four times as long as the inactivity threshold. An idle group can therefore receive several guarantees while the stream is still in the same world. Of the overrides to C over the whole continuation, 8,451 of 9,971 and 8,300 of 10,000 ended on an old world.

Each update count below is for the indicated run alone. Several examples can produce a single update. Forced counts are assignments of the newest example, grouped by its final frame.

| Run | Updates A | Updates B | Updates C | Forced new | Forced to C | Forced to C on Orbit |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Base 1 | 239,171 | 236,936 | 0 | 0 | 0 | 0 |
| Plain 1 | 99,296 | 99,799 | 0 | 0 | 0 | 0 |
| Hunger 1 | 19,082 | 99,435 | 16,795 | 18,891 | 9,971 | 1,520 |
| Known 1 | 99,294 | 99,231 | 52,289 | 0 | 0 | 0 |
| Base 2 | 236,863 | 239,134 | 0 | 0 | 0 | 0 |
| Plain 2 | 99,250 | 99,812 | 0 | 0 | 0 | 0 |
| Hunger 2 | 13,993 | 99,996 | 11,719 | 19,175 | 10,000 | 1,700 |
| Known 2 | 99,254 | 99,243 | 52,446 | 0 | 0 | 0 |

Counting only examples contained in one Orbit visit, including replay, C learned from 3,189 and 1,888 examples under Hunger. With labels it received 67,363 and 67,728. The intervention delivered optimization steps but little consistent training on the new world.

### Which path produced the forecast?

These are percentages of frozen inputs for which each group would win on recent error. Each entry covers 2,048 starting points across two late checkpoints. Known still used labels for its reported forecasts.

| Run | A on Breakout | B on Breakout | B on Discs | B on Orbit | C on Orbit |
| --- | ---: | ---: | ---: | ---: | ---: |
| Plain 1 | 100.00 | 0.00 | 100.00 | 100.00 | 0.00 |
| Hunger 1 | 0.20 | 99.80 | 100.00 | 99.80 | 0.10 |
| Known 1 | 100.00 | 0.00 | 98.00 | 0.00 | 100.00 |
| Plain 2 | 100.00 | 0.00 | 100.00 | 100.00 | 0.00 |
| Hunger 2 | 1.32 | 98.68 | 100.00 | 99.80 | 0.00 |
| Known 2 | 100.00 | 0.00 | 100.00 | 0.29 | 99.71 |

Running a single path on every input gives the following +16 accuracies. In both Hunger runs, B alone matches the selected square score. The original A path alone never found the ball within two pixels in this comparison. No automatic method uncovered a hidden high-performing C path.

| Run | Ball via A | Ball via B | Food via B | Square via B | Square via C |
|---|---:|---:|---:|---:|---:|
| Plain 1 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| Hunger 1 | 0.00 | 7.08 | 10.52 | 28.42 | 0.00 |
| Known 1 | 0.00 | 0.00 | 0.00 | 0.00 | 0.10 |
| Plain 2 | 0.00 | 0.00 | 26.42 | 18.21 | 0.00 |
| Hunger 2 | 0.00 | 5.30 | 26.66 | 18.70 | 0.00 |
| Known 2 | 0.00 | 0.00 | 27.86 | 0.00 | 7.62 |

## Did the old groups see motion?

After seeing the low scores, we counted distinct +16 images across the same 1,024 open starting points per world. The [diagnostic](../dev/recruit_variation.py) regenerated the labeled path and checked its pixel errors against the saved readings at all three horizons. This was an additional check after training. It did not affect the tests.

At 240k both A groups returned a single repeated image on Breakout, despite 1,002 distinct true futures. On Discs the first B group also returned a single image. The second returned 1,024 distinct images and scored 23.63% on food. Distinct outputs alone do not establish useful predictions. They do confirm that three of the four groups started this comparison with no variation in their +16 images on their own world.

By 340k the labeled A in seed 2 produced 1,024 distinct Breakout forecasts. It still scored 0% on the ball. The labeled A and B in seed 1 each continued to produce a single repeated image on their own world.

In [vm-00203](../00203-joint-long/README.md), with half the parameters active per path, the labeled average at 240k was 81.14% on the ball and 29.52% on food. Here each path uses a third. The poor result with one partition and two seeds motivates a capacity check. We have not isolated the contributions of the smaller groups, the specific random connections and optimization.

## Next

First restore the two working labeled halves from vm-00203 and add a separately stored, randomly initialized group of the same size. Run the labeled continuation alone on this schedule. This costs 50% more stored weights than the fixed budget here but keeps the original two paths intact and gives the spare as many active weights. Check that all three can predict their own worlds before comparing ways to recruit the spare. If they can, try reserving a learning opportunity for sequences **all** trained groups predict poorly. Inactivity alone triggered many updates on the familiar worlds.

## Detector checks

Each entry is the same final two-checkpoint average as above. Hits and missed detections are percentages of eligible targets. RMSE is root mean squared pixel error in gray levels. The Orbit reader checks for a single compact bright patch, then measures its centroid. Copying the last frame scored 0% on the square at all three horizons.

| Run | Target | +8 | +16 | +32 | Missing at +16 | RMSE at +16 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Plain 1 | ball | 0.00 | 0.00 | 0.00 | 100.00 | 14.27 |
| Hunger 1 | ball | 11.40 | 7.08 | 2.19 | 85.05 | 8.95 |
| Known 1 | ball | 0.00 | 0.00 | 0.00 | 100.00 | 14.27 |
| Plain 2 | ball | 0.00 | 0.00 | 0.00 | 96.73 | 12.66 |
| Hunger 2 | ball | 7.42 | 5.25 | 1.54 | 87.62 | 9.41 |
| Known 2 | ball | 0.00 | 0.00 | 0.00 | 96.68 | 11.91 |
| Plain 1 | food | 0.00 | 0.00 | 0.00 | 100.00 | 28.41 |
| Hunger 1 | food | 50.24 | 10.52 | 0.56 | 26.39 | 25.52 |
| Known 1 | food | 0.00 | 0.00 | 0.00 | 100.00 | 28.38 |
| Plain 2 | food | 69.41 | 26.42 | 3.88 | 5.25 | 22.57 |
| Hunger 2 | food | 70.51 | 26.66 | 3.49 | 5.86 | 22.52 |
| Known 2 | food | 71.14 | 27.86 | 4.08 | 5.81 | 22.28 |
| Plain 1 | square | 0.00 | 0.00 | 0.00 | 100.00 | 29.15 |
| Hunger 1 | square | 64.70 | 28.42 | 8.45 | 1.56 | 23.72 |
| Known 1 | square | 48.34 | 0.10 | 0.00 | 99.90 | 28.60 |
| Plain 2 | square | 55.81 | 18.21 | 4.15 | 1.42 | 25.11 |
| Hunger 2 | square | 58.01 | 18.70 | 3.61 | 2.05 | 24.76 |
| Known 2 | square | 58.69 | 7.62 | 0.93 | 61.67 | 24.44 |

## Question

In [vm-00203](../00203-joint-long/README.md) two groups that had already learned different worlds kept their roles through 240k ticks. What happens to a group with no experience? A practiced predictor might win the first examples of a new world even if it predicts them poorly. Then the unused group never gets to improve. We test whether giving an idle group a limited turn to learn can break that cycle.

## Design

Split all 4,113,348 parameters of Eight into thirds with one random permutation, seed 211. Every path has 1,371,116 trainable entries, including its share of biases and normalization weights. Inactive entries are zero for both learning and prediction. Each group has its own AdamW state and takes one step on its assigned examples whenever it gets any. A tick supplies one new 32-frame window and seven draws from all windows seen so far, beginning at tick 32. The replay history includes windows crossing world changes.

For each of two seeds, train A on Breakout and B on Discs using world labels for 240k ticks. C has its initial random weights and zero optimizer steps. This supplies both original roles so we can study the arrival of a third world in isolation. It also lets us check how well each narrower path can forecast. Seed 1 starts with Breakout and seed 2 with Discs. Each visit lasts 2,000 ticks. A world pauses while another is in view.

Restore the same weights, optimizer states and replay history for each of three 100k continuations per seed. The first 4,000 ticks continue the old schedule. At tick 244,001 introduce [Orbit](../dev/orbit.py), one bright 9 × 9 square on a 64 × 64 field. It moves in a circle at a constant angular speed. Training resamples the centre, radius, direction, phase and speed every 500 Orbit frames. Repeat Orbit, the first old world and the second old world 16 times, ending at 340k ticks after 32k Orbit observations. Each continuation sees identical inputs and replay draws within its seed.

| Rule | Learning | Inference |
|---|---|---|
| Plain | Each group predicts the last eight observations from the preceding 24. The lowest sum of squared pixel errors before the update wins that example. Ties go to the first of A, B, C. | Use the same error rule on observed frames. |
| Hunger | As Plain. After 500 ticks without the newest example, give the longest idle group up to 100 consecutive new examples. End the guarantee when it wins naturally. Replay always uses raw errors. Turn off guarantees after 328k. | Use raw errors throughout. |
| Known | Assign each example by the world of its final frame, including C for Orbit. | Supply the world label. |

The automatic rules receive no world label or switch signal. A frozen forecast keeps the same path throughout its rollout. Only the selected group learns from a given example. Several groups can update on a tick if they win different examples.

## How to read the test

- **Recruitment** requires A on Breakout, B on Discs and C on Orbit on at least 95% of single-world windows during the final 12k ticks without guarantees. Test new and replayed windows separately for every world in both seeds. Also check other permutations to catch a change of roles.
- **Accuracy** is the percentage of visible targets predicted within two pixels 16 ticks ahead. Missing detections fail. Average 256 starting points per recording with equal weight for each of four open recordings (1001 and 3001–3003), then equal weight for 334k and 340k. For Discs, count both food targets. Keep the final exam closed.
- **Skill** requires at least 20% for the ball, 10% for food and 20% for the square, and at most a three percentage point deficit against Known on any world. Each old world must also stay within three points of its own 240k starting score or improve. Apply all thresholds before rounding. Full success requires both skill and recruitment in both seeds.
- **Hunger advantage** requires recruitment plus at least three points over Plain for Orbit in both seeds, with at most a three-point loss on either old world.

## Reproduction

Use the project's GPU and CPU Python environments. The [Makefile](Makefile) reads the old training streams from [vm-00196](../00196-returns/README.md) via `TAPES` and recording fingerprints and visibility from [vm-00170](../00170-two-worlds/README.md) via `MIXED`. Both default to the archived data directories. Orbit is generated from seeds.

Run from this directory with a fresh local output directory. The overnight queue uses one RTX 3090 for training and starts the CPU [scorer](../dev/recruit_forecast.py) with `--follow` for each run. These commands score the same checkpoints after training.

```sh
export OUT="$(mktemp -d)"
make prepare
make test
make parity CARD=0
make train CARD=0
make -j4 score THREADS=4
make tables
make check
make media THREADS=4
```

The [training audit](../dev/recruit_check.py) reconstructs the streams, replay, routing, optimizer clocks and restored state. It writes visit counts and assignments to `events.json`. The [tables](../dev/recruit_eval.py) use those counts and the frozen forecasts to produce `skills.json`. The [recount](../dev/recruit_recount.py) checks the raw forecasts and choices independently. The [media script](../dev/recruit_media.py) uses the first four regular starting points in recording 1001 for seed 1. The commands write under `$OUT`. The archived run is at `~/data/research/visual-motor-agent/exp_00204/`.

The GPU comparison matched three independent masked models on 166 synthetic batches and 336 updates through two reloads. All 97 tests passed. The CPU recount checked 600 recording files spanning 50 sets of three frozen paths. Before the first trained checkpoint was scored, we corrected a configuration check in the reader to include the model defaults. A regression test now writes and reloads all three paths. Training was unaffected.

To repeat the additional image check from this directory, use the same output folder as above.

```sh
export MIXED="${MIXED:-$HOME/data/research/visual-motor-agent/exp_00170}"
for run in Base_s1 Base_s2 Known_s1 Known_s2
do
  (cd ../dev && CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 \
    ./venv/bin/python -Bu recruit_variation.py --out "$OUT" --mixed "$MIXED" --run "$run")
done
```
