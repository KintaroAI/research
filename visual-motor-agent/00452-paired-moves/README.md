# vm-00452 · Can one Transformer answer “What if I move this way?”

**Complete · 2026-12-25.** Source `exp/vm-00452` · [Plan](../tasks/00467-paired-moves.md) · [Reproduce](Makefile)

**With its own commands and imagined feedback, one Transformer drew all four outcomes correctly on 219/288 mazes after 500k movements. It solved 243/288 with real feedback, but predicted all five alternative outcomes correctly on only 27/288.** Supplied commands gave 479/562 exact legal moves and 181/590 exact blocked moves. Internal walls were the main weakness.

[Try all five commands](/home/user/data/research/visual-motor-agent/exp_00452/comparison.html) · [Video](/home/user/data/research/visual-motor-agent/exp_00452/videos/forecast.mp4) · [500k scores](/home/user/data/research/visual-motor-agent/exp_00452/eval/500000/summary.json) · [Weights](/home/user/data/research/visual-motor-agent/exp_00452/demo/weights/500000.npy)

[All five right](/home/user/data/research/visual-motor-agent/exp_00452/comparison.html#command/1/L/500000) · [Cursor lost on Right](/home/user/data/research/visual-motor-agent/exp_00452/comparison.html#command/9/R/500000) · [Fourth imagined board goes wrong](/home/user/data/research/visual-motor-agent/exp_00452/comparison.html#dream/59/4/500000) · [Shortest click](/home/user/data/research/visual-motor-agent/exp_00452/comparison.html#play/1/9/500000) · [Stuck at the end](/home/user/data/research/visual-motor-agent/exp_00452/comparison.html#play/3/32/500000)

## Change just the command

Take the same history and the same board. Supply Up, Down, Left, Right and Click one at a time. For every command, run a fresh forecast and compare the result with the real effect of that command. All five means every board is exact on that maze. Joint also requires the command to remain readable in each result.

| Training movements | Correct boards /1,440 | Moved /562 | Blocked /590 | Missed click /288 | Light /1,440 | All five /288 | Joint /288 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0 | 0 | 0 | 0 | 288 | 0 | 0 |
| 25,000 | 0 | 0 | 0 | 0 | 1,309 | 0 | 0 |
| 50,000 | 37 | 10 | 18 | 9 | 1,440 | 0 | 0 |
| 100,000 | 127 | 33 | 69 | 25 | 1,440 | 0 | 0 |
| 250,000 | 479 | 201 | 99 | 179 | 1,440 | 0 | 0 |
| 500,000 | 928 | 479 | 181 | 268 | 1,440 | 27 | 27 |

The 500k model predicted 928/1,440 complete boards (64.4%). Copying the current board gets 878/1,440 (61.0%) because many commands have no effect. The model correctly drew 479 changes that copying misses, but lost 429 unchanged boards. The net gain was 50. It passed the changed-board comparison and missed the planned majority criterion for all five.

![Five different commands issued on one maze](images/accuracy.png)

## Does the command explain which board appears?

We checked this again after seeing the early results. If the model ignores the command, shuffling predictions among the five actions on one maze should make little difference. Wrong pairing is the mean number correct over all 44 ways to reassign the five forecasts so that no command keeps its own. Fixed uses the original forecast’s second frame as the same guess for every action.

| Movements | Correct pairing /1,440 | Wrong pairing /1,440 | Fixed /1,440 | Own /288 | Teacher /288 | Other legal /274 | Both legal /382 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0 | 0.0 | 0 | 0 | 0 | 0 | 0 |
| 25,000 | 0 | 0.0 | 0 | 0 | 0 | 0 | 0 |
| 50,000 | 37 | 38.75 | 8 | 8 | 5 | 5 | 0 |
| 100,000 | 127 | 114.0 | 96 | 23 | 20 | 13 | 0 |
| 250,000 | 479 | 167.0 | 99 | 71 | 111 | 90 | 25 |
| 500,000 | 928 | 251.0 | 122 | 240 | 259 | 220 | 259 |

Own scores the command chosen by the model. Teacher uses the canonical shortest command. Other legal covers moves that change the cursor and differ from the teacher, including alternative shortest routes. Both legal counts pairs of distinct legal directions on the same maze where both outcomes were predicted correctly. Each maze contributes up to six pairs.

Changing only the lamp made a measurable difference. Correctly paired commands gave 928 exact outcomes against 251 expected with wrong pairing. The model also got **220/274** legal alternatives to the scripted teacher right. Yet [splitting collisions by type](/home/user/data/research/visual-motor-agent/exp_00452/contacts.json) showed just **49/387** correct at an internal wall versus **132/203** at an edge. The [contact analysis](../dev/paired_contacts.py) distinguishes these cases using the true starting boards after inference.

## First observation after a scene change

At 25k every inserted command reproduced the previous maze, with the previous goal and walls. Reading the light alone would miss that failure. We therefore also counted copies of the previous scene and copies of the current board. Varying counts mazes where at least two commands produced different cursor, goal or wall readings. Missing and duplicate objects use shared error labels. Different answers can still be wrong.

| Movements | Cursor /1,440 | Goal /1,440 | Walls /1,440 | Previous scene /1,440 | Copied start /1,440 | Varying /288 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 878 | 0 | 0 | 1,440 | 0 | 0 |
| 25,000 | 878 | 0 | 0 | 1,440 | 0 | 0 |
| 50,000 | 94 | 839 | 796 | 0 | 48 | 128 |
| 100,000 | 130 | 1,423 | 1,418 | 0 | 163 | 80 |
| 250,000 | 479 | 1,440 | 1,439 | 0 | 294 | 245 |
| 500,000 | 928 | 1,440 | 1,440 | 0 | 454 | 288 |

In a separate [brightness check](../dev/paired_contrast.py) we ranked all 36 cells by how much brighter the nine cross pixels were than their local background, excluding the ring pattern. We rejected ties and nonpositive peaks. At 500k the strongest cross was at the right destination for [536/562 legal moves](/home/user/data/research/visual-motor-agent/exp_00452/eval/500000/contrast.json). The full board was right on 479. Of the 83 failures, 53 had a missing cursor, 24 had multiple cursors and six gave a unique wrong position. The peak check assumes one cursor and can forgive faint marks or extra cursors. It does not change the main score.

## Four imagined movements without feedback

Teacher commands supply the first four actions of the shortest demonstration, one at a time. Model commands use the Transformer’s own choices. Each case feeds the predicted board pixels into the next step. One forecast reads all four actions and results from the original eight outputs in one pass. In each case we score the actual consequences of the commands used. A blocked move can earn credit when the forecast correctly shows no motion. All columns require every board correct from step one, out of 288 starts.

| Movements | Teacher 1 | 2 | 3 | 4 | Model 1 | 2 | 3 | 4 | One forecast 4 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 25,000 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| 50,000 | 5 | 0 | 0 | 0 | 8 | 3 | 2 | 1 | 0 |
| 100,000 | 20 | 0 | 0 | 0 | 23 | 6 | 2 | 0 | 0 |
| 250,000 | 111 | 106 | 102 | 100 | 71 | 41 | 36 | 31 | 0 |
| 500,000 | 259 | 251 | 248 | 246 | 240 | 228 | 221 | 219 | 0 |

At 500k, supplying the four teacher actions one by one gave **246/288** complete four-board sequences (85.4%). With the model choosing actions from its own imagined boards the count was **219/288** (76.0%). The original eight-frame forecast got zero complete sequences. The sequential version uses more forward passes and can choose a different route, so this compares ways of using the model. The teacher case supplies the next command even if an earlier prediction went wrong.

## Does it navigate with real feedback?

The simulator executes the brightest command and supplies the real board after each step. The model has 32 decisions including the click. The first two columns count an optimal move and a match to the specific teacher. Blocked and missed refer to the first choice. Four planned requires all four original moves to be optimal. Eight executed requires eight consecutive optimal decisions with real feedback. Shortest includes an immediate click at the end. All counts are out of 288.

| Movements | Optimal first | Teacher first | Blocked | Missed | Four planned | Eight executed | Solved | Shortest |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 74 | 52 | 162 | 0 | 0 | 0 | 0 | 0 |
| 25,000 | 113 | 91 | 140 | 0 | 17 | 1 | 0 | 0 |
| 50,000 | 116 | 85 | 132 | 0 | 23 | 2 | 0 | 0 |
| 100,000 | 127 | 92 | 116 | 0 | 23 | 1 | 0 | 0 |
| 250,000 | 156 | 119 | 106 | 0 | 36 | 58 | 125 | 41 |
| 500,000 | 226 | 194 | 34 | 0 | 65 | 191 | 243 | 181 |

The 500k model solved **243/288** games (84.4%), including 181 on a shortest route. [vm448](../00448-maze-moves/README.md) solved 228 and took 180 shortest routes on these mazes at 1M. Its first move was optimal on 238 starts versus 226 here. The histories, vision, number of movements, training stream and losses all differ. These counts provide context only.

### Predicted consequences during actual play

The real board is only appended after the prediction. Successful clicks count as decisions. We exclude their unpredictable replacement boards from the accuracy denominator. Later moves exclude the first decision on each maze. These populations vary with the chosen policy.

| Movements | Reached | Solved | Decisions | Blocked | Missed clicks | Exact boards | Exact when moved | Later moves exact |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 0 | 0 | 9,216 | 4,379 | 4,608 | 8,596/9,216 | 0/229 | 0/103 |
| 25,000 | 1 | 0 | 9,216 | 8,438 | 0 | 7,898/9,216 | 0/778 | 0/630 |
| 50,000 | 13 | 0 | 9,216 | 6,402 | 0 | 3,471/9,216 | 5/2,814 | 0/2,658 |
| 100,000 | 16 | 0 | 9,216 | 5,994 | 0 | 2,033/9,216 | 1,299/3,222 | 1,290/3,050 |
| 250,000 | 125 | 125 | 7,247 | 4,619 | 2 | 2,855/7,122 | 2,269/2,501 | 2,203/2,319 |
| 500,000 | 243 | 243 | 5,187 | 1,099 | 1 | 4,073/4,944 | 3,795/3,844 | 3,557/3,590 |

At initialization the agent drew 8,596 correct boards but zero of the 229 that required movement. Evaluating all decisions together can reward a policy that stalls. In the inserted-command test every checkpoint faces the same 562 real moves. During play the model chooses which situations to encounter.

At 500k the model predicted 3,795/3,844 actual movements correctly in play (98.7%). The same policy repeatedly chose moves into obstacles. Of the 1,099 blocked attempts, 1,091 hit an internal wall, and the model drew just 270 of those outcomes correctly. At the first decision it got 238/254 of its own legal moves right. Later it got 3,557/3,590. These later histories and moves are selected by the policy, so they do not establish how it would do on every alternative.

## How can one model answer two questions?

Each movement creates two frames. The first displays a command over the board before the move. The second holds that command lit over its actual result. An unchanged board is correct after a collision or a missed click.

1. **Choose a command.** Give the model 24 real frames ending with a result. Read the brightest of the five command squares in its first forecast. Keep the entire current board from the input.
2. **Ask for the consequence.** Draw the issued command on the current board and slide the history forward one frame. Run the same model again. Read the board in the first forecast. The model has seen the command but has no access to its outcome.
3. **Advance.** In a game we append the real result. In imagination we append the predicted pixels. Either way the executed command stays lit with the same speckles. We never substitute a template board for a predicted one.

The encoder compresses the 24 frames into six codes. One 2,699,200-parameter Transformer predicts two codes, which decode to eight frames. This now spans four movements. Inserting a command requires a new forward pass. Editing a light in a decoded forecast cannot influence the rest of that forecast. There is no dedicated action head, phase label, maze ID or simulator state input.

## Training and checks

The [fresh predictor](../dev/pairedbase.py) uses vm445’s seed 23301. The [paired vision checkpoint](../00451-paired-vision-tuning/README.md) stays frozen. We generated a new continuous stream with seed 46701, excluding all 899 wall patterns in the held set and its histories. The agent encountered 26,853 layouts with 25,688 distinct wall patterns. The teacher takes a shortest path and clicks on the goal. Away from the goal a 20% chance of uniform sampling gave 94,692 random commands, 75,618 of which differed from the teacher. The stream included 27,341 blocked directions, 18,877 missed clicks and 26,852 successful clicks.

[Training](../dev/paired_train.py) uses one dense Adam step at 0.00003 for each pair of overlapping windows, with all targets available. The first 16 movements fill the windows. At movement 17 we can update the forecasts for movement 13. The policy sees twelve complete prior movements. The outcome window drops the oldest frame and adds the supplied command, keeping the input at 24 frames. In each forecast we stop supervision before an exploratory command or a replacement maze. The outcome of an exploratory command is supervised once the command is part of the input. We never train a policy to imitate a randomly chosen move.

The objective adds the mean squared error of complete valid four-frame codes to the mean squared pixel error of valid frames. The first frame in each window gets four times the pixel weight. We made 499,984 updates. There were 405,295 supervised first commands and 473,132 supervised first results. Tests freeze all weights. We used no training replay, temperature, search or visit penalties. The closed exam stayed sealed.

The [evaluation](../dev/paired_eval.py) uses the exact 288 starts from vm450, with 96 in each distance band of 8–11, 12–15 and 16–20 moves. The history ends with a successful click revealing a new maze. A directional action is optimal when it reduces the remaining shortest distance by one. Either choice earns credit on a tie. A click is optimal at the target. A correct board requires all 36 tile classes to match. These are semantic reads of decoded pixels. The command is read independently by the highest mean brightness in the order Up, Down, Left, Right, Click.

The [training checks](../dev/paired_check.py) regenerate the stream, check the simulator, compare an independent rendering of a million frames and locate the first forbidden training label in every window. The [evaluation checks](../dev/paired_verify.py) rebuild the histories and outcomes, recalculate all main scores and repeat a sample of forward passes on CPU. The [response analysis](../dev/paired_response.py) uses the same saved predictions, with no additional games or learning.

Run `make test run OUT=/tmp/vm452-copy` in this folder with the vm451 archive, then `make replay OUT=/tmp/vm452-copy`. The latter verifies the first and last 500 updates. A fresh folder is required. [Rendering code](../dev/paired_media.py) · [Training settings](/home/user/data/research/visual-motor-agent/exp_00452/demo/config.json) · [Archive hashes](/home/user/data/research/visual-motor-agent/exp_00452/SHA256RESULT)

One seed, one generator and one fixed set of open mazes limit the conclusion. The first command always follows a scene change. Correct action effects during play and imagined sequences do not establish that the agent used its predictions for planning. The policy always chose directly from the first forecast. The command permutation, first-versus-later, faint-cursor and collision breakdowns were added after reading early outputs.

A [clean copy of the tag](/home/user/data/research/visual-motor-agent/exp_00452/tag-verification.log) passed 150 tests, the visual audits and CPU checks. It reproduced the full training stream, replayed the first and last 500 updates including Adam state, and regenerated every evaluation from the saved weights. The predictions, scores, images, viewer and video matched byte for byte.

## Next

Try increasing the share of examples where a supplied move hits an internal wall. Keep those moves out of the policy targets. Check all five commands on fresh starts and on boards several steps into a maze. Track movement accuracy, wall accuracy and actual clicks together before deciding whether separate Transformers are needed.
