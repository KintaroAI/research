# vm-00438 · What survives 1,000 passes through board vision?

**Complete · 2026-12-25.** Source `exp/vm-00438` · [Plan](../tasks/00453-vision-loop.md) · [Reproduce](Makefile)

**The first pass cleans the image. Repetition corrupts many boards, most often by turning a gray obstacle into a cursor cross.** Starting clean, 644 of 1,224 clips still had the correct objects at pass 1,000. Starting noisy, 648 did. Most failures occurred in the first ten passes. The command stayed readable throughout.

[Inspect individual frames](/home/user/data/research/visual-motor-agent/exp_00438/comparison.html) · [Watch the progression](/home/user/data/research/visual-motor-agent/exp_00438/videos/forecast.mp4) · [Scores](/home/user/data/research/visual-motor-agent/exp_00438/summary.json) · [Tile changes](/home/user/data/research/visual-motor-agent/exp_00438/objects.json)

![The upper board preserves its obstacle. On the lower board the gray obstacle becomes a second cross.](images/accuracy.png)

## Where the damage happens

We froze the [20k Denoise encoder and decoder](../00437-board-vision/README.md). Each pass takes the four decoded frames, rounds them to the usual 8-bit game pixels and feeds them directly back through vision together. There is no averaging, Transformer, learning, command execution or new observation. Only the noisy start has added Gaussian noise, with a standard deviation of 50 gray levels at the input to pass one.

Both conditions use the same 612 held layouts twice, once unlit and once with a command. A correct clip requires the cursor, target and obstacle or its absence in exactly the right places in every frame. As in vm-00437, we match the 7×7 tiles against the original sharp templates. Pixel errors are mean absolute differences from the clean target on the 48×48 board area, measured in gray levels out of 255.

| Pass | Correct from clean | Correct from noisy | Clean board error | Noisy board error |
|---:|---:|---:|---:|---:|
| Input | 1,224 | 1,211 | 0.000 | 32.296 |
| 1 | 1,224 | 1,223 | 0.309 | 0.389 |
| 2 | 1,185 | 1,184 | 0.376 | 0.369 |
| 5 | 961 | 989 | 0.626 | 0.614 |
| 10 | 766 | 760 | 0.866 | 0.868 |
| 50 | 653 | 658 | 1.007 | 1.005 |
| 100 | 648 | 649 | 1.010 | 1.011 |
| 200 | 644 | 648 | 1.013 | 1.013 |
| 500 | 644 | 648 | 1.015 | 1.013 |
| 1,000 | 644 | 648 | 1.015 | 1.013 |

The noisy set shows why pixel error alone can mislead. A second pass slightly improves average board error while losing 39 previously correct clips. Small, important objects occupy very few pixels. Over occupied tiles, error grew from 3.23 to 15.60 gray levels for clean starts and from 3.75 to 15.56 for noisy starts.

## What replaced the obstacle?

| Appearance of the original obstacle at pass 1,000 | Clean start | Noisy start |
|---|---:|---:|
| Still a block | 305 | 309 |
| Cursor cross | 494 | 501 |
| Blank cell | 65 | 54 |
| Total clips containing an obstacle | 864 | 864 |

All four frames agreed on these final obstacle labels. A changed obstacle was the only tile error on 537 clean starts and 525 noisy starts. On boards without obstacles, 350/360 clean and 351/360 noisy starts still had every object correct. Including all layouts, only 52.6% and 52.9% of clips passed at the end. Both missed the planned 99% board retention threshold.

For both conditions all 612 lit commands retained their brightest square on every pass. No unlit board crossed the activation threshold. The speckled patterns inside the active squares still changed. Over the full image no clip at pass 1,000 exactly matched pass 999 or formed a two-step cycle. The average board change from pass 999 to 1,000 was only about 0.004 gray levels in both sets. No clip returned to a fully correct board after failing a pass. The last new failures were at passes 178 and 147 respectively. An incorrect scene can persist while the remaining pixel changes are tiny.

## Scope and checks

This is one frozen checkpoint and one fixed set of probes. Brightness rounding is part of the feedback path. These results say how repeated image reconstruction behaves. They cannot establish stability of a latent-only rollout, effects of new game observations or whether the same failures occur with floating-point feedback.

First-pass pixels matched vm-00437 exactly. An independent verifier checked all saved readouts, the recorded transitions and 96 sampled CPU reconstructions within one gray level. The closed exam remained sealed.

A [clean copy of the tag](/home/user/data/research/visual-motor-agent/exp_00438/tag-verification.log) passed 42 tests, the visual audits and CPU checks. It regenerated the scores, still image, interactive viewer and video byte for byte. A separate run of the same evaluation code reproduced all 2,448,000 pass records and all saved images byte for byte.

## Next

Test a second reconstruction during training. Feed the first output back in and supervise both outputs against the same clean target. Check whether this prevents extra crosses and preserves the strong first pass, using these same 1,000-pass tests.
