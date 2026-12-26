# vm-00450 · Does frozen vision preserve a command and its result?

**Complete · 2026-12-25.** Source `exp/vm-00450` · [Plan](../tasks/00465-paired-vision.md) · [Reproduce](Makefile)

**Frozen vision preserved both halves of just 269/1,440 command and result pairs in one grouping and 0/1,440 in the other. The cursor was the only object the reader lost.** All 23,040 commands were read correctly across the two groupings. The paired format needs a new vision check before Transformer training.

[Compare all five actions](/home/user/data/research/visual-motor-agent/exp_00450/comparison.html) · [Video](/home/user/data/research/visual-motor-agent/exp_00450/videos/forecast.mp4) · [Scores](/home/user/data/research/visual-motor-agent/exp_00450/summary.json) · [Independent checks](/home/user/data/research/visual-motor-agent/exp_00450/logs/verify.log)

## What changed?

We want to choose a move, insert its command and ask a Transformer what will happen. First we checked whether the frozen [vm444 Moving encoder and decoder](../00444-moving-board/README.md) could reproduce a correct answer supplied in full. This test involves no prediction or learning.

Each [vm448 maze](../00448-maze-moves/README.md) starts with the last twelve real events before the probe. Each event has two frames. The first shows the command over the old board. The next keeps exactly the same speckled command lit over the result. The board can stay the same when a move is blocked or a click misses.

We tried Up, Down, Left, Right and Click separately on all 288 mazes. Each branch repeats its chosen command once, then follows two shortest-path commands. We read all eight frames. The first command and result are the main test. A correct pair requires the right brightest square and all 36 cells correct in both frames. The plan required at least 99% correct pairs in each grouping, or 1,426 of 1,440.

## Where did the cursor go?

Vision compresses four frames together. The same action can appear in two positions when we advance the input history by a single frame.

- **Aligned** groups begin with a command. Its result is the second frame in the same group.
- **Shifted** groups end with a command. Its result is the first frame in the next group. We supply the last three real history frames and one following command to complete the groups. We score only the same eight frames as before.

| What survived | Aligned | Shifted |
| --- | ---: | ---: |
| First command with the old board | 1,440/1,440 | 0/1,440 |
| First result with the new board | 269/1,440 | 1,440/1,440 |
| Both frames of the first pair | 269/1,440 | 0/1,440 |
| Both frames when the cursor moved | 269/562 | 0/562 |
| Both frames after a blocked direction | 0/590 | 0/590 |
| Both frames after a missed click | 0/288 | 0/288 |
| Both frames of the repeated command | 1,155/1,440 | 0/1,440 |
| All five first pairs on the same maze | 0/288 | 0/288 |
| All eight frames on a branch | 0/1,440 | 0/1,440 |
| Correct command across the eight frames | 11,520/11,520 | 11,520/11,520 |
| Correct board across the eight frames | 8,624/11,520 | 6,896/11,520 |

![Original and reconstructed command and result frames](images/accuracy.png)

Every error in those 23,040 board reads was a missing cursor under the original tile templates. The goal and walls always matched. Some cursor signal may remain in the pixels or the latent representation. The test measures whether the displayed cursor is readable with the same scoring rule as the earlier forecasts.

A [follow-up brightness check](/home/user/data/research/visual-motor-agent/exp_00450/contrast.json) used the known cursor position. Its nine pixels average 168 gray levels in the original against a background of 37. On frames where the reader missed the cursor, the median of that average was 78.3 aligned and 55.9 shifted. The [calculation](../dev/pairedvision_contrast.py) describes how faint it became. Finding the position without knowing it in advance is a separate question.

The 288 input histories also showed the problem. All 6,912 commands survived and 5,201 boards did. All 344 successful click pairs that revealed a new maze were exact, yet no complete 24-frame history was exact.

## Why this matters

The earlier codec trained on legal movements and clicks. Alternating command and result frames routinely show the same cursor position twice. The grouping matters even with identical source frames. The result raises a concern about this visual representation and leaves open whether a Transformer can learn the effects of supplied commands. A successful read of the result alone would hide the entire problem in the shifted grouping.

## Verification and reproduction

Run `make test run OUT=/tmp/vm450-copy` from this directory using the vm444 data archive. The [probe builder](../dev/paired.py) and [reconstruction code](../dev/pairedvision.py) save raw and decoded pixels. The [independent check](../dev/pairedvision_verify.py) regenerates game states and lamp patterns, validates the held histories against hashes from vm448, reads every tile and repeats sample reconstructions on CPU. The largest sampled CPU/GPU difference was one gray level. The [viewer](../dev/pairedvision_media.py) reads the saved images. The negative result is recorded in `summary.json` as `pass: false`. The closed exam stayed sealed.

A [clean copy of the tag](/home/user/data/research/visual-motor-agent/exp_00450/tag-verification.log) passed 147 tests, the visual audits and CPU checks. All decoded frames, scores, figures, viewer and video matched byte for byte.

## Next

Adapt vision to both positions of a command and to repeated boards, blocked moves, missed clicks and scene changes. Repeat this exact readout before relying on the codec for a one-Transformer intervention test.
