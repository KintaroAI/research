# vm-00451 · Can paired training keep the cursor visible?

**Complete · 2026-12-25.** Source `exp/vm-00451` · [Plan](../tasks/00466-paired-vision-tuning.md) · [Reproduce](Makefile)

**After 20k vision updates all 1,440 first command and result pairs were readable in both groupings, up from 269 and zero. All five interventions survived on all 288 mazes.** All 288 histories and every eight-frame branch passed the tile and command checks. This clears vision for the action-conditioned Transformer test.

[Interactive comparison, 107 MiB](/home/user/data/research/visual-motor-agent/exp_00451/comparison.html) · [Blocked Left](/home/user/data/research/visual-motor-agent/exp_00451/comparison.html#aligned/2/L/1) · [Video](/home/user/data/research/visual-motor-agent/exp_00451/videos/forecast.mp4) · [Scores](/home/user/data/research/visual-motor-agent/exp_00451/summary.json) · [Vision weights](/home/user/data/research/visual-motor-agent/exp_00451/vision_20000.pt)

## Retesting the same frames

In [vm450](../00450-paired-vision/README.md) the cursor often faded when the board stayed still between frames. We fine-tuned the [vm444 Moving codec](../00444-moving-board/README.md) and asked it to reconstruct the exact same held pixels. Each maze has five branches. We try one command twice and follow a shortest route twice. Each command appears over the old board, then over its actual result. Aligned four-frame groups start with a command. Shifted groups end with one.

| Readout | Original aligned | Adapted aligned | Original shifted | Adapted shifted |
| --- | ---: | ---: | ---: | ---: |
| First command and old board /1,440 | 1,440 | 1,440 | 0 | 1,440 |
| First command and result /1,440 | 269 | 1,440 | 1,440 | 1,440 |
| Both frames correct /1,440 | 269 | 1,440 | 0 | 1,440 |
| All five first pairs /288 | 0 | 288 | 0 | 288 |
| Cursor moved /562 pairs | 269 | 562 | 0 | 562 |
| Direction blocked /590 pairs | 0 | 590 | 0 | 590 |
| Click missed /288 pairs | 0 | 288 | 0 | 288 |
| Repeated command /1,440 pairs | 1,155 | 1,440 | 0 | 1,440 |
| Complete eight-frame branches /1,440 | 0 | 1,440 | 0 | 1,440 |

![Left into a boundary with both frame groupings](images/accuracy.png)

Each grouping passed the prespecified 99% first-pair threshold. All 11,520 commands in each grouping were readable before and after tuning. The number of exact boards rose from 8,624 aligned and 6,896 shifted to 11,520 in each. In the input histories, 6,912/6,912 boards were readable after tuning, up from 5,201. All 344 successful click pairs that changed the layout passed before and after.

## What did vision learn from?

The [generator](../dev/pair_stream.py) produced 500,000 movements, or a million frames, with world seed 46601. We excluded all 899 held wall patterns, including the histories. The 20,102 layouts used 19,431 distinct wall patterns with 6–10 obstacles and shortest distances of 8–20. At the target the game clicks. Elsewhere a uniform command replaces the shortest-path teacher with probability 0.4. Of 192,444 such draws, 153,904 differed from the teacher. This produced 55,852 blocked moves, 38,379 missed clicks and 20,101 successful clicks.

The [training code](../dev/pairadapt.py) continued from the 40k Moving checkpoint with fresh AdamW at 0.0001 and no weight decay. We sampled 960,000 four-frame clips with replacement over 20,000 batches. Each batch had 24 clips starting at a command and 24 starting at a result. Both alignments used the same eligible decision indices, omitting the last possible command-start clip. A second noisy pass trained the model to reconstruct from its own output. Each pass used independently sampled noise with scale from 0 to 25 and the same clean target. We evaluated the fixed final checkpoint.

## Scope and verification

The codec receives the correct future pixels in this test. Reading the brightest square and matching all 36 cells does not require identical pixels. This result cannot establish command understanding, prediction ability or robustness to repeated imagined frames. We tested one initialization on the same open mazes that revealed the problem. The closed exam stayed sealed.

Run `make test run OUT=/tmp/vm451-copy` with the vm444 and vm450 archives. The [evaluator](../dev/pairadapt_eval.py) checks the hash of the original probe file. The [independent verifier](../dev/pairadapt_verify.py) checks all movements, layouts, frames and clip indices, samples 288 training clips, checks optimizer state and reads every evaluation tile. The largest sampled CPU/GPU reconstruction difference was one gray level. [Verification log](/home/user/data/research/visual-motor-agent/exp_00451/logs/verify.log) · [Viewer code](../dev/pairadapt_media.py) · [Archive manifest](/home/user/data/research/visual-motor-agent/exp_00451/SHA256RESULT)

A [clean copy of the tag](/home/user/data/research/visual-motor-agent/exp_00451/tag-verification.log) passed 119 tests, the visual audits and CPU checks. The complete 20,000-update run reproduced the training inputs, weights, optimizer state, scores, images, viewer and video byte for byte.

## Next

Freeze these weights. Use one Transformer to propose a move, then issue a fresh forecast after inserting that command over the old board. Test all five commands from the same history against the simulator.
