# vm-00435 · Double Ramp, then continue practice to one million decisions

**Complete · 2026-12-25.** Source `exp/vm-00435` · [Plan](../tasks/00450-grown-practice.md) · [Reproduce](Makefile)

**The doubled student retained all 180 two-target games. It finished with six fewer obstacle wins and never solved a straight-line detour at any sampled checkpoint.** The extra 500,000 demonstrations added only 152 new starting layouts. None required a detour. The run shows what happened with growth and further practice together. We did not train a six-block student on this same second half.

[Explore the layouts](/home/user/data/research/visual-motor-agent/exp_00435/layouts.html) · [Compare the moves](/home/user/data/research/visual-motor-agent/exp_00435/comparison.html) · [Watch the video](/home/user/data/research/visual-motor-agent/exp_00435/videos/forecast.mp4) · [Scores](/home/user/data/research/visual-motor-agent/exp_00435/summary.json)

![Cursor retention and obstacle transfer before and after growth](images/accuracy.png)

## What changed at 500k?

We took the Ramp student after exactly 500,000 demonstrated decisions in [vm-00432](../00432-long-teachers/README.md), before any autonomous training. We inserted six blocks before the final normalization, using [vm-00414](../00414-double-depth/README.md). The student grew from 6 to 12 blocks and from 2,699,200 to 5,398,400 trainable parameters. The board stayed at six by six cells. The encoder and decoder stayed frozen. The student reads 24 frames and predicts eight, four for the lit command and four for the board that follows it.

Each new attention and feedforward output projection started at zero. The residual connections passed the input through unchanged. We applied the same insertion to Ramp's separate moving teacher. Each model retained its own original weights. Both reproduced all archived forecast fields and actions on 396 empty-board checks and 360 obstacle checks at the boundary. The 396 checks include 180 withheld starts, 180 matched familiar starts and 36 immediate click checks.

The original parameters kept their Adam moments and 500,000 updates. The new ones started with zero moments and zero updates. All parameters were enabled immediately. On the first step, only the output projections changed within the new blocks. Their initial zeros blocked the gradients to earlier weights inside those blocks. One dense update per demonstration used the original learning rate of 0.00003. The student continued to pay 0.571546 times its latent and pixel disagreement with the moving teacher, which followed 0.0001 of the way toward the student after every update. The scripted player supplied every action. The moving teacher provided an additional forecast in the loss.

We regenerated the seeded stream through one million decisions and checked the full first half against the original boards, commands, obstacles and command lights. Only decisions 500,001 through 1,000,000 received new updates. The same episode crosses the boundary. The cursor moved from cell 16 to 10 on the last pre-growth decision, then to 4 and clicked the goal. There was no restart, sampling, training replay or autonomous play.

## How random are the layouts?

A starting layout is an ordered triple of distinct cells for cursor, target and obstacle. There are 36 × 35 × 34 = **42,840** possibilities. A new target after a click counts as a start when it receives its first decision. A target in progress at the growth boundary counts only in the first half. Frames displaying command lights, intermediate positions and a target discarded before any decision add no starts.

| Training stream | Decisions | Target starts | Distinct starts | Eligible layouts |
|---|---:|---:|---:|---:|
| Demonstrations before growth | 500,000 | 113,527 | 20,137 | 20,291 |
| Demonstrations after growth | 500,000 | 113,365 | 20,096 | 20,291 |
| Full demonstration sequence | 1,000,000 | 226,892 | 20,289 | 20,291 |
| Separate vm-00432 autonomous play | 500,000 | 71,277 | 25,907 | 40,392 |

The generator draws randomly within a restricted set. Two obstacle neighbors per target are reserved for evaluation, one per axis. That removes 2,448 triples. The demonstrator also excludes 180 cursor–target pairs and any starting pair whose horizontal-first path crosses a withheld pair. This leaves 672 of the 1,260 ordered cursor–target pairs. The obstacle is always placed away from the entire demonstrated route. It cannot appear in its previous cell on a refresh.

**The extra 500k decisions introduce just 152 new starting layouts.** Of the 20,096 distinct starts after growth, 19,944 already occurred before growth. Across the full million the two missing starts were (0, 12, 35) and (2, 8, 17), in row-major cell numbering from zero. Both occurred as intermediate positions. Including intermediate decisions with the cursor away from the target covers all 20,291 eligible triples. None of the 480 possible straight-line obstructions can be a demonstration start.

For comparison, the earlier autonomous run could draw all 1,260 cursor–target pairs and balanced on-route and off-route obstacles with a fair coin. Only 3,096 of the 40,392 allowed triples obstruct the usual route, yet they accounted for 35,801 of 71,277 starts. All 336 allowed straight-line detours occurred, while 144 remained reserved. That earlier run branched from the same six-block checkpoint. It used a different data distribution, a lower learning rate and the student's own actions. It cannot serve as a control for the effect of depth.

## Frozen student checks

Totals count successful games after the indicated number of demonstrations. Each test starts over from the original open boards with learning, visit penalties and sampling disabled. A two-target game requires both clicks, each within 12 decisions. Each obstacle game allows 12 decisions. The two forced directions are subsets of the 360 obstacle tests. A diagonal pair requires both layouts solved in exactly three moves each.

| Demonstrations | Two targets of 180 | Obstacles of 360 | Horizontal of 72 | Vertical of 72 | Pairs of 36 |
|---|---:|---:|---:|---:|---:|
| 500,000 | 180 | 48 | 0 | 0 | 0 |
| 500,500 | 180 | 43 | 0 | 0 | 0 |
| 503,000 | 180 | 44 | 0 | 0 | 0 |
| 506,000 | 180 | 48 | 0 | 0 | 0 |
| 512,000 | 180 | 38 | 0 | 0 | 0 |
| 525,000 | 180 | 41 | 0 | 0 | 0 |
| 550,000 | 180 | 40 | 0 | 0 | 0 |
| 575,000 | 180 | 36 | 0 | 0 | 0 |
| 600,000 | 180 | 39 | 0 | 0 | 0 |
| 650,000 | 180 | 37 | 0 | 0 | 0 |
| 700,000 | 180 | 36 | 0 | 0 | 0 |
| 750,000 | 180 | 36 | 0 | 0 | 0 |
| 800,000 | 180 | 36 | 0 | 0 | 0 |
| 850,000 | 180 | 36 | 0 | 0 | 0 |
| 900,000 | 180 | 36 | 0 | 0 | 0 |
| 950,000 | 180 | 36 | 0 | 0 | 0 |
| 1,000,000 | 180 | 42 | 0 | 0 | 0 |

**Retention passed.** At every check the student followed the same shortest paths through all 180 two-target games, 1,783 decisions in total per check. This test was saturated before growth. Our threshold was 171 at both 950k and one million.

**Obstacle improvement and transfer failed.** The original 48 obstacle wins consisted of all 36 games with a clear horizontal-first route and 12 of 324 with a blocked route. We looked for 66 total wins and at least 12 of the 144 straight-line detours at both late checks. At 950k the student won only the 36 clear games. At one million it won those same 36 and recovered six of its original blocked-route wins. It added no wins relative to the starting set. It never solved a straight-line detour or both members of a paired test in three actions apiece.

The worst obstacle score, 36, first appeared at 575k. The immediate decline after growth was uneven. At 506k the original 48 wins were intact again. At 525k the student had gained five different wins while losing all 12 original blocked-route wins. At the end it changed the opening move on 87 of 360 boards and the action sequence on 147. The six recovered games all had different action sequences from their original solutions. On 223 trials the final student bumped into the obstacle. None of those trials ended in a successful click.

The moving teacher, evaluated independently, went from 52 to 36 obstacle wins. It retained all 180 two-target wins and never solved a straight-line detour at either check. Its final obstacle wins were exactly the 36 clear games. The student and teacher made different opening moves on 73 of 360 tests at the end. This one continuation cannot identify the effect of the teacher or of the added capacity separately.

### Same relative layout, different result

In the [replay](/home/user/data/research/visual-motor-agent/exp_00435/comparison.html), compare obstacle trials **298 and 346**. The second moves the cursor, target and obstacle two rows down together. At growth the student solved both with the same seven decisions. At one million it solved 298 in six decisions. On 346 it moved up twice and clicked ten times in the wrong place. This illustrates sensitivity to position. It does not establish that the model stores a separate answer for every board.

## Verification and reproduction

Run from this directory with a fresh output path, the standard vm-00222 and vm-00432 data archives and an RTX 3090. This command includes the 500,000 new training updates.

```sh
export OUT="$(mktemp -d)"
make test run
```

The independent checks reconstructed all one million demonstrations, compared 37 sampled video windows with the packed inputs and replayed the open tests. The CPU check compared both predictors across growth, verified separate Adam ages at seven checkpoints and found changed weights in each of the six new blocks. The GPU check matched 37 sampled predictions and losses, the first 20 updates and the final update, including the moving teacher. The browser checks covered all 42,840 layouts in each of four views, 259 comparison values and 103 rendered images. We also checked 139 recorded boards in the 104-second video. The closed exam stayed sealed.

A [clean copy of the tag](/home/user/data/research/visual-motor-agent/exp_00435/tag-verification.log) passed 255 tests, the action audits and sampled optimizer checks. It regenerated all one million demonstrations and, using saved checkpoints, reproduced the forecasts, scores, graphics, HTML and video byte for byte. This verification did not repeat the full training.

## Next

For the generalization question, change what the player demonstrates. Include both horizontal and vertical blocked routes in the practice set, still excluding the reserved target–obstacle combinations. Measure transfer with learning disabled on the same boards. To isolate the effect of doubling, the necessary control is to keep the original six blocks and train on precisely the same 500,000 additional demonstrations. Neither follow-up was run here.
