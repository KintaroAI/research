# vm-00194 · Restoring parts of a model after a switch

**Complete · 2026-12-18.** Source `exp/vm-00194` · [Task 00208](../tasks/00208-parts.md) · [Makefile](Makefile) · [Model assembly](../dev/parts.py)

**After 20k ticks in the new world, only restoring all three old modules recovered the original skill in either order.** The best partial combination located 0.25% of old balls versus 84.90% with the full frozen model. In the opposite order the best partial combination located 1.25% of old food targets versus 34.23% with the full model. Even with the correct world supplied, swapping whole modules did not reduce the extra storage needed under our rule. No fixed combination met both skill requirements.

The earlier checkpoint tells a different story for Discs. After 2k ticks of Breakout, the old encoder and transformer could still use the updated decoder to locate 28.88% of food targets. The fully updated model located 3.61%. By 20k ticks that same swap scored 0.20%. This makes the timing of the switch important when testing how much of a skill is accessible.

![Two orders and both ages for every combination of frozen and updated modules. The two unmodified models lead on their own worlds.](images/parts.png)

## Forecasts 16 frames ahead

Each pair of percentages shows training seeds 1 and 2 in order. The frozen parts are taken from the start of the switch. We test on the earlier world after 20k ticks on the other one.

| Frozen parts | Code | Old ball | Old food |
|---|---|---:|---:|
| All | FFF | 81.68 / 88.11 | 34.08 / 34.38 |
| Encoder | FUU | 0.00 / 0.00 | 0.00 / 0.00 |
| Transformer | UFU | 0.00 / 0.00 | 0.29 / 0.15 |
| Decoder | UUF | 0.00 / 0.00 | 1.27 / 1.22 |
| Encoder and transformer | FFU | 0.00 / 0.50 | 0.05 / 0.34 |
| Encoder and decoder | FUF | 0.00 / 0.00 | 0.88 / 0.34 |
| Transformer and decoder | UFF | 0.20 / 0.00 | 1.12 / 1.07 |
| None | UUU | 0.00 / 0.00 | 0.00 / 0.00 |

With Breakout first, the best partial restoration at 20k used the old encoder and transformer. It missed the ball entirely on 97.23% of eligible targets. With Discs first, the best partial restoration used only the old decoder. The food reader missed just 3.56% of targets, yet it located only 1.25% within two pixels. The alternate centre reader also scored 1.25%. The reader often found a candidate far from the true centre.

Only one partial restoration cleared the new-task lead rule against the frozen model. With Discs first, restoring the decoder alone produced 7.72% hits on new balls versus 63.95% with all updated weights. The whole frame could still be badly wrong. At +16 its root mean square error was 55.20 grey levels out of 255, compared with 8.67 for UUU. On the earlier Discs task its frame error was 51.69 versus 21.30 for FFF. For Breakout first the best partial restoration on old balls, FFU, had an error of 34.49 versus 7.41 for FFF.

### Effect of retaining the updated decoder

The FFU combination keeps 82.8% of a second model. Its two other modules are frozen, so comparing it to FFF isolates the effect of using the updated decoder with those modules.

| Earlier world | New ticks | +8 | +16 | +32 | +64 | +100 |
|---|---:|---:|---:|---:|---:|---:|
| Breakout | 2k | 3.23 | 3.12 | 2.24 | 0.45 | 0.40 |
| Breakout | 20k | 0.25 | 0.25 | 0.20 | 0.15 | 0.10 |
| Discs | 2k | 64.72 | 28.88 | 5.66 | 0.56 | 0.46 |
| Discs | 20k | 0.81 | 0.20 | 0.15 | 0.00 | 0.05 |

The early Discs score was 32.08% and 25.68% on the two seeds. Neither retained that level at 20k. This probe cannot distinguish a decoder that lost the old representation from modules that adapted together and became incompatible. It also leaves open whether small changes distributed through all three modules could work.

## What was restored

We took the four models used in [vm-00192](../00192-switch-gate/README.md). Each had learned one world for 120k ticks, then trained on the other. We used the Ordinary continuation from [vm-00190](../00190-fast-consolidation/README.md), with no fast decay or transfer, after 2k and 20k ticks. Each order has seeds 1 and 2. This study required no new training.

Each of the three letters describes the weights for one module in **encoder, transformer, decoder** order. F takes the frozen weights from the switch. U takes the updated weights from the same run. For example, FUF restores the old encoder and decoder around the updated transformer. The same choice applies throughout a forecast.

| Part | Learned parameters | Share |
|---|---:|---:|
| Encoder | 707,104 | 17.2% |
| Transformer | 2,699,200 | 65.6% |
| Decoder | 707,044 | 17.2% |
| Total | 4,113,348 | 100.0% |

For the storage comparison we assume a perfect choice of world. We keep UUU for the new task and count the extra parameters we need from the old model for the earlier task. This omits the costs of deciding which world is present, optimizer state and replay. In a second test the same fixed combination must predict both worlds with no choice at all.

The [Eight model](../dev/latent_wm.py) sees 64 real observations and uses the latest 24. It encodes four-frame clips and predicts two future clips per pass. It continues on its own predicted codes for 100 frames without learning. We score 256 starts on each of four open recordings per world, 1001 and 3001–3003. The final recording 2001 stays closed. Each eligible fully visible active ball or food centre must be located within two pixels. Missing detections count as misses. We average the four recordings and two seeds equally.

We fixed the decision at 20k ticks of new training and a forecast horizon of +16. Restoring the old skill requires a lead of at least three percentage points over UUU on both seeds in at least three common recordings and no shortfall larger than three points against FFF in any of the eight seed-recording pairs. To handle both worlds, a fixed combination must also beat FFF on the new task by the same rule and keep within three points of UUU or better in all eight pairs. The 2k checkpoint is descriptive. A successful combination shows compatibility in these forecasts. Failure could also arise from a change in the representation passed between modules.

## Reproduction

Use the source tag and run these commands from this directory. The [Makefile](Makefile) defaults to the archived vm-00190 sources and vm-00170 open recording hashes under `~/data/research/visual-motor-agent/`. Override `PREVIOUS`, `MIXED` and the CPU `PYTHON` interpreter if needed.

```sh
OUT=$(mktemp -d /tmp/vm194.XXXXXXXX)
export OUT
make test
make -j8 score
make tables check media
```

[Assembly and scoring](../dev/parts.py) use the recorded weights with four CPU threads per worker. All partial combinations get fresh forecasts. FFF and UUU reuse the original per-object readings. [Tables](../dev/parts_tables.py) summarize those records. The [independent check](../dev/parts_check.py) compares all 64 assemblies against 12 source checkpoints, recounts 384 new and 96 original records and verifies parameter counts and all 16 decisions.

The data archive is `~/data/research/visual-motor-agent/exp_00194/`. The [movie](../dev/parts_media.py) in `videos/parts.mp4` shows 24 observed frames and predictions through +32, pausing at +16. It uses four fixed starts per world from recording 1001, training seed 1 and 20k new ticks. Rows show the two orders, with truth, FFF, each single-module restoration and UUU in columns.

## Next

Try storing compressed differences across the entire model. Compare the same parameter or byte budget against the whole-module substitutions here. Test the resulting forecasts before relying on a selector.
