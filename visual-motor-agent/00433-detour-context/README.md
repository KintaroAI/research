# vm-00433 · Why Ramp missed vertical detours

**Complete · 2026-12-25.** Source `exp/vm-00433` · [Plan](../tasks/00448-detour-context.md) · [Reproduce](Makefile)

**Ramp can route around a vertical obstruction. Its success depends heavily on where the obstruction sits.** On the same 192 vertical trials, sliding the obstacle one cell toward the cursor raised the frozen student's wins from **1 to 152**. On the original 72 vertical tests, restoring recent frames alone added zero wins. The visit rule added six. Neither intervention recovered half the failures.

[Play the comparison](/home/user/data/research/visual-motor-agent/exp_00433/comparison.html) · [Watch the video](/home/user/data/research/visual-motor-agent/exp_00433/videos/forecast.mp4) · [Read the scores](/home/user/data/research/visual-motor-agent/exp_00433/summary.json)

![Matched detours for both frozen students](images/accuracy.png)

## Why compare these boards?

The [long run](../00432-long-teachers/README.md) produced an apparent contradiction. Ramp clicked 1,321 of 1,747 vertical detours in autonomous play and zero of 72 on the open unassisted test. Live play supplies recent frames and discourages revisits. The test also reserves particular combinations of target and obstacle. We varied each of these factors with the final Ramp and Mean students frozen after 500k demonstrations and 500k autonomous decisions. The moving teachers took no part in prediction.

A forced detour starts with the cursor, block and target on one row or column, block strictly between them. Each trial allows 12 decisions including the click. Reset supplies 24 copies of the first board. Carry supplies 20 preceding frames and four copies of the new board. Each command is read from the average predicted brightness of its square across four frames. With visits enabled, a known successor costs 0.18 per visit, halving every four decisions. This memory starts empty for every target. The simulator executes the winning command. The student sees that command lit with noise and the real resulting board.

We reproduced all 360 original obstacle forecasts per student. Removing the original 8-bit rounding changed zero action paths on the 144 forced detours of either student. All remaining comparisons use unrounded brightness. With the original lighting, visits raised vertical wins from 0 to 6 for Ramp and 8 to 23 for Mean. Carry gave the same counts as reset in both cases. Ramp won all 72 horizontal trials in each condition and Mean won 66.

## Which layouts transfer?

There are 240 layouts per axis. Of these, 72 were reserved and all have the obstacle next to the target. Another 48 have it next to the target on the familiar side, and 120 have it farther away. Both students encountered all 336 eligible starting layouts and zero reserved ones during autonomous play.

Each of the 480 layouts gets four contexts. For each cursor we reuse four real post-click histories from the last 100k decisions, two per student. We substitute the new board in the last four frames. Both students get identical inputs and command lighting for the same condition. The first repetition preserves original feedback lighting on the reserved layouts. The 1,920 trials per condition reuse histories, layouts and lights.

| Student and layouts | Trials | Reset | Reset + visits | Carry | Carry + visits |
|---|---:|---:|---:|---:|---:|
| Ramp · reserved vertical | 288 | 1 | 24 | 0 | 22 |
| Ramp · familiar vertical, adjacent | 192 | 168 | 168 | 168 | 168 |
| Ramp · familiar vertical, farther | 480 | 376 | 376 | 376 | 376 |
| Ramp · reserved horizontal | 288 | 288 | 288 | 288 | 288 |
| Ramp · familiar horizontal, adjacent | 192 | 180 | 188 | 180 | 188 |
| Ramp · familiar horizontal, farther | 480 | 480 | 480 | 480 | 480 |
| Mean · reserved vertical | 288 | 33 | 92 | 34 | 92 |
| Mean · familiar vertical, adjacent | 192 | 88 | 88 | 92 | 92 |
| Mean · familiar vertical, farther | 480 | 220 | 236 | 220 | 236 |
| Mean · reserved horizontal | 288 | 265 | 265 | 265 | 265 |
| Mean · familiar horizontal, adjacent | 192 | 180 | 180 | 180 | 180 |
| Mean · familiar horizontal, farther | 480 | 456 | 456 | 456 | 456 |

On reserved vertical trials with reset, visits gained 23 wins for Ramp and 59 for Mean, losing none. With carry the gains were 22 and 58, again losing none. Changing only reset to carry without visits cost Ramp one and gained Mean one. With visits the same history change gained one and lost three for Ramp and changed no wins for Mean. Even with carry and visits Ramp solved only ten of the 72 vertical layouts at least once, three in all four contexts.

**Hold the endpoints fixed.** On the 48 reserved layouts per axis with at least three cells of travel we can move the block one cell toward the cursor. Only the obstruction changes in the starting image. In reset without visits, Ramp gained 151 vertical wins and lost none (1 to 152 of 192). Mean gained 72 and lost none (20 to 92). With carry and visits the changes were 13 to 152 and 60 to 92, with no losses. The corresponding horizontal change under reset was 192 to 192 for Ramp and 177 to 180 for Mean (four gained, one lost).

**Hold the spacing fixed.** When cursor and target are exactly two steps apart vertically, each group has 24 layouts with the obstacle halfway. With carry and no visits Ramp won 0/96 reserved and 92/96 familiar trials. Mean won 13/96 and 48/96. With visits those pairs became 9 and 92 for Ramp, 32 and 48 for Mean. This descriptive comparison still changes absolute positions. In the one-cell intervention, both spacing and exposure change. These tests cannot isolate memorization or attribute the gap to the teacher.

## Where the moves fail

On the 288 reserved vertical trials with reset, unaided Ramp never reached the goal on 287. It issued 1,837 clicks away from the target. It hit the obstacle 857 times and proposed repeating the blocked action on 713 of 776 opportunities immediately after a collision. With visits the rule changed 1,184 commands across 269 trials, including all 77 immediate repeat proposals. Collisions fell to 190, yet 258 trials never reached the target and six arrived too late to click. Every trial with time to click succeeded.

Mean behaved differently. It made only two misplaced clicks without visits and repeatedly pushed into the block (2,061 repeat proposals in 2,130 opportunities). With visits collisions fell from 2,347 to 344 and misplaced clicks rose to 283. It failed to arrive 191 times and arrived too late five times. Preventing a repeated move can change the failure without producing a good route.

## Replaying actual starts

For every resolved detour in the old stream we restored the board and original lighting, and either restored the real history or used reset frames. Each student sees its own recorded starts. The online column uses the evolving student from the recording. All other columns use its final weights throughout. Each start follows a click or a reset. The final 100k includes both.

| Student and starts | Trials | Online | Reset | Reset + visits | Carry | Carry + visits |
|---|---:|---:|---:|---:|---:|---:|
| Ramp · vertical | 1,747 | 1,321 | 1,403 | 1,403 | 1,403 | 1,403 |
| Ramp · after a click | 1,593 | 1,208 | 1,278 | 1,278 | 1,278 | 1,278 |
| Ramp · after reset | 154 | 113 | 125 | 125 | 125 | 125 |
| Ramp · final 100k vertical | 320 | 267 | 268 | 268 | 268 | 268 |
| Ramp · horizontal | 1,881 | 1,859 | 1,853 | 1,876 | 1,853 | 1,876 |
| Mean · vertical | 1,747 | 719 | 712 | 753 | 721 | 762 |
| Mean · after a click | 1,384 | 557 | 550 | 581 | 559 | 590 |
| Mean · after reset | 363 | 162 | 162 | 172 | 162 | 172 |
| Mean · final 100k vertical | 313 | 147 | 139 | 146 | 140 | 147 |
| Mean · horizontal | 1,780 | 1,722 | 1,716 | 1,716 | 1,716 | 1,716 |

Ramp won exactly the same set of recorded vertical starts under all four frozen conditions. Against online play, carry with visits gained 95 and lost 13 for Ramp and gained 44 and lost one for Mean. Near the end the aggregate counts differed by one and zero. These familiar starts come from the students' own play. Their frequency and difficulty differ from the reserved grid. The main risk in using live success as a measure of generalization is that it misses this difference.

## Verification and reproduction

From this directory, with the vm-00222 vision and vm-00432 run archives in the standard data folder, use a fresh output directory on the RTX 3090.

```sh
export OUT="$(mktemp -d)"
make test run
```

The verifier independently reconstructs the histories, lighting, transitions, commands and visit penalties. It checked 128 sampled forecasts per student on CPU. All 256 brightest commands matched, with maximum absolute brightness differences below 0.000631 for Ramp and 0.000127 for Mean. The full student forecasts use the GPU. The browser check covered 76 displayed boards and 124 outcome cells, and the video check covered 240 rendered boards. Each approach has one student on a common training seed. No training, new lives or closed exam were used.

A [clean copy of the tag](/home/user/data/research/visual-motor-agent/exp_00433/tag-verification.log) passed 141 tests, the action audits and the sampled CPU forecast checks. From the two earlier archives it regenerated all inputs, forecasts, scores, graphics, HTML and video byte for byte.

## Next

Test whether mild sampling can break the loops, first with frozen students and then during continued learning. Score both continued students with sampling removed. A stronger test of the exposure explanation would rotate the excluded obstacle combinations across training runs while leaving the evaluation grid fixed.
