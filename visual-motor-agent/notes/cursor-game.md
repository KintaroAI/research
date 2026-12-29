# Cursor game

The [earlier notes](ordered-context.md) cover the cursor worlds and baselines through [vm-00417](../00417-cursor-width/README.md). Each decision uses 24 observed frames to predict eight frames. The first four show the command squares on the current board, the last four show the resulting board. Each target allows 12 decisions, including the click.

## vm-00419 · Can the cursor model keep playing while learning from its own moves?

[Report](../00419-self-play/README.md). The `selfplay_train.py` modes Raw and Lit choose an unrounded command before learning. The game supplies the board. They differ in both command history and detached targets. Run `selfplay_eval.py` for both test displays, `selfplay_verify.py` to audit live predictions and updates, `selfplay_scores.py` for individual decisions and games, `selfplay_media.py` for the viewer and video, and `selfplay_timing.py` for the extra chart. Use signed positions before computing direction. At 32 updates Raw averaged a winning opening brightness of 43.13 versus unlit 48 and solved nothing. Lit matched all 54,273 live moves before its first error and used only Right and Click after turn 54,275. Its mean training loss fell as it lost the game. Count held-board visits during off-path moves, and compare the late checks separately from the running average. To separate effects, cross the feedback in the target with that in the history.

## vm-00418 · How much can a million more demonstrations teach a smaller cursor model?

[Report](../00418-cursor-million/README.md). The `cursormillion_train.py` continuation retains vm-00417 Adam state and reconstructs the original prefix with the same seed. Carry command history across 25k chunks. Times are cumulative, so 1.1M means one million additional steps. Use `cursormillion_eval.py` for fixed gameplay, `cursormillion_verify.py` for independent training checks, `cursormillion_scores.py` for paired starts and threshold crossings, and `cursormillion_media.py` for the viewer and video. W24 first cleared 80% at 600k and ended at 177/180 pairs. W12 ended just four first clicks short of 80%, yet clicked only 2/36 newly aligned starts. W4 ended at 19/180 first clicks. A short training budget can make a capable smaller model look unable to learn.

## vm-00420 · What makes a cursor keep pushing against a wall?

[Report](../00420-cursor-loops/README.md). Use `cursorloop_train.py` to restore vm-00419 Lit at 50k and vary learning or action selection. Try keeps a per-episode list of attempted commands per visible board. Rest skips updates on repeated outcomes, including some successful clicks. Hold and Skip use hindsight about turn 54,274. Use `cursorloop_verify.py` for independent action and update checks, `cursorloop_eval.py` for unassisted Standard games, `cursorloop_scores.py` for coverage, game results and pixel errors, and `cursorloop_media.py` for playback. Normal reproduced every original command prediction over the window. Skipping a single update still lost the game. At 0.000003 Slow kept all 180 pairs. Compare motion with new outcomes, reversals and unassisted play. On the failed predictor, inhibition more than doubled the rate of new outcomes within episodes in the final 1,000 decisions but left 15 first clicks in the fixed test. These are short, selected continuations.

## vm-00421 · Can familiarity help a slow learner explore without losing the cursor game?

[Report](../00421-cursor-familiarity/README.md). Use `cursorfade_train.py` to resume Lit at 50k and adjust decisions by familiarity. For each tried action on the current board, subtract 0.18 times the visits to its last observed outcome, with a four-turn half-life and an episode reset. Compare independently reconstructed decisions in `cursorfade_verify.py`, sampled forecasts and Adam updates in `cursorfade_audit.py`, unassisted games in `cursorfade_eval.py` and `cursorfade_scores.py`, and the viewer from `cursorfade_media.py`. Both 100k continuations at 0.000003 took identical actions, solved all 22,690 resolved live targets and finished with identical weights. No tried command was available on any live turn. The frozen failed model moved more with assistance but completed just 101/560 targets, like hard inhibition in vm-00420. In the exploratory fixed-weight check `cursorfade_playback.py`, a single Left–Right loop accounted for all three missed pairs at 100k. One override per affected start solved them. Do not count identical checkpoints or repeated visits to this same failure as independent evidence. Test blocked moves before inferring any effect on learning.

## vm-00422 · Can a cursor learn to avoid visible obstacles through play?

[Report](../00422-cursor-obstacles/README.md). Use `cursorblock_world.py` for a visible square that changes on a successful click or timeout. Each of the 36 goals has two adjacent block cells reserved for frozen tests. `cursorblock_train.py` resumes vm-00411 Ordinary with its original moments and slows learning to 0.000003. Explorer uses vm-00421 familiarity per target. `cursorblock_verify.py` replays live moves, `cursorblock_audit.py` checks GPU forecasts and Adam, `cursorblock_eval.py` plays unassisted games, `cursorblock_check.py` reconstructs them, `cursorblock_scores.py` compares them and `cursorblock_media.py` renders the viewer. At zero the block changed 80/114 matched first moves, including 43 immediate wrong clicks. At 25k Ordinary clicked on every obstacle decision. Explorer got moving but needed continuing assistance and eventually lost most empty-board skill. The three paired successes at 12k were all above-left. Check performance by direction and separate changes in raw commands from overrides. Measure the visual effect of a new marker before introducing it as an obstacle.

## vm-00423 · Does a familiar obstacle make detours easier to learn?

[Report](../00423-visible-practice/README.md). Use `cursorpractice_train.py` to repeat the vm-00411 demonstrations with one visible obstacle off the route. `cursorpractice_audit.py` rebuilds the teaching stream and checks sampled updates. `cursorpractice_live.py` and `cursorpractice_verify.py` reuse the vm-00422 autonomous loop and checks. `cursorpractice_eval.py` and `cursorpractice_check.py` add matched off-route controls using both studies’ weights. `cursorpractice_scores.py`, `cursorpractice_media.py` and `cursorpractice_detours.py` compare clicks, early decisions, movement, retention and exact layouts. At zero, visible practice raised off-route success from 21 to 179 of 180. At 100k Explorer solved 31 forced detours, 20 left and 11 up. Of 76 identical opening collisions at zero and 100k, it changed its second command on 1 then 63 with help off. All 63 changes were to Up. This exploratory check in `cursorpractice_response.py` selects on both checkpoints. Count anticipation separately. Neither model solved any three-turn pairs at 75k or 100k.

## vm-00424 · Does briefly raising the learning rate on a successful click help?

[Report](../00424-click-boost/README.md). Use `cursorboost_train.py` with the vm-00423 practice checkpoint. The optional rate schedule in `cursorblock_train.py` writes a persistent device scalar before each update so CUDA graph replay sees the change. `cursorboost_verify.py` checks the first 20 steps including the first boost and return to normal. `cursorboost_eval.py`, `cursorboost_scores.py`, `cursorboost_arrival.py` and `cursorboost_media.py` separate live play from unaided tests. The 13,520 boosted updates included 3,462 successes. Mean rate rose 6.76%. At 100k Boost had 62 opportunities to click in the 360 obstacle games and clicked immediately on 60, versus 114 of 114 with a constant rate. The hit did not retroactively change the rates for the preceding route.

## vm-00425 · Does reinforcing the route to a click help Explorer?

[Report](../00425-eligibility/README.md). Use `cursortrace_train.py` and vm-00423 practice. Trace adds half the weighted mean of earlier displacements’ gradients on a hit. The trace decays by 0.75 per decision and clears on hit or timeout. Mean uses the constant 0.0000032028 matching vm-00424. `cursortrace_verify.py` checks the event sequence and reconstructs early and final updates. `cursortrace_eval.py`, `cursortrace_scores.py`, `cursortrace_stability.py` and `cursortrace_media.py` compare four runs. Trace achieved 72.4% live hits versus Constant’s 65.6%. At 100k it solved 123 vs 114 obstacles and kept 97 vs 45 empty pairs. It held 34 of 36 detours between the final checks but none across 50k, 75k and 100k. Higher live success did not meet the target for unassisted improvement.

## vm-00426 · Does sampling help Explorer learn routes?

[Report](../00426-temperature/README.md). Use `cursortemp_train.py` with the vm-00423 visible practice checkpoint. Sample from the familiarity-adjusted command scores at 0.03 or 0.05, or move between 0.01 and 0.05 in response to repeated boards. All arms keep vm-00425 movement credit. `cursortemp_verify.py` reconstructs the action draws and checks selected updates. `cursortemp_eval.py` removes both kinds of assistance. `cursortemp_scores.py`, `cursortemp_credit.py` and `cursortemp_media.py` separate the original prediction, adjusted winner and executed action. Adaptive sampled a different action from the adjusted winner 5,218 times. Of those actions, 674 displaced the cursor on an attempt that ended successfully. Its 74.2% live vs 72.4% for Trace hides a drop to 50.5% vs 62.6% in the last 10k. At 100k each solved 38 detours but only 23 in common. Both fixed temperatures lost most of the empty game.

## vm-00427 · Does sampling only after a repeated board help?

[Report](../00427-on-repeat/README.md). Use `cursortemp_train.py --arm Repeat` with vm-00423 practice. Sample at 0.05 after any repeated board in the current attempt, otherwise take the winner after the familiarity penalty. The same draw sequence as vm-00426 advances even on greedy turns. Use `--repeat` for the audit and frozen tests. `cursorrepeat_scores.py`, `cursorrepeat_escape.py`, `cursorrepeat_choices.py` and `cursorrepeat_media.py` cover the two controls and the new run. Repeat sampled on 22,964 turns and changed 6,240 moves. Overall live success matched Adaptive to one decimal at 74.2%. Repeat retained all ten 50k detour wins through 100k but solved only 67 empty games at the end, down from 153 at 75k. It missed the required obstacle gain over Trace. The rules differ both on new boards and in how high the temperature rises on the first repeat.

## vm-00428 · Does lowering the learning rate on success help?

[Report](../00428-click-dip/README.md). Use `cursorboost_train.py --dip` with vm-00423 practice. Change the rate from 0.000003 to 0.0000015 on success and the next three updates, renewing on each hit. Use `--dip` in the verifier and frozen evaluator. Run `cursordip_scores.py`, `cursordip_openings.py` and `cursordip_media.py` with the two archived controls. Dip succeeded on 27.8% of resolved live targets versus 65.6% for Constant. It retained 7/180 empty games and solved 48/360 obstacle games at 100k. It opened Left on 60/75 empty starts with a target to the right. The mean nominal rate fell to 0.000002845305. The comparison changes both the mean rate and timing.

## vm-00429 · Can a second predictor protect Explorer without replay?

[Report](../00429-teachers/README.md). Use `cursorteach_train.py --arm Frozen` for a fixed teacher, `Slow` for an exponential moving average with a 0.0001 step or `Reward` to reduce the moving teacher’s penalty to 0.1 on the successful click and the following three updates. All start at vm-00423 practice. Use `cursorteach_control.py` to run the matched Explorer. Control and the archived Constant are separate in the data files. Both use no teacher. The two `cursorteach*verify.py` scripts check actions and selected updates. `cursorteach_eval.py` tests the students and the moving teachers separately. Add `--control` for the matched control. Use `cursorteach_scores.py`, `cursorteach_retention.py` and `cursorteach_media.py` to recount games and render the comparison. At 100k, the student trained with a moving teacher and a weaker penalty after successful clicks kept 180/180 empty games and solved 195/360 obstacle boards. The matched no-teacher control kept 14 and solved 53. Both students with moving teachers reached 87.3% live success versus 63.1% without a teacher. Reward solved 46/144 forced detours and missed every upward one. The fixed teacher preserved all empty games but the student solved no forced detours at 100k. Reward lowered its penalty on 47,606 updates, so compare it with constant weight 0.571546 to isolate timing. Even with identical seeds, the two no-teacher runs diverged after 4,697 shared commands.

## vm-00430 · Does the timing of a weaker teacher penalty matter?

[Report](../00430-mean-penalty/README.md). Run `cursormean_train.py` with vm-00423 practice and the vm-00429 archive. It checks Reward’s time average, then uses 0.571546 throughout. Use `cursorteach_eval.py --mean` for the new student and moving teacher. `cursormean_verify.py` checks the commands, coefficient and updates. `cursormean_scores.py` compares Control, Slow, Reward and Mean. `cursormean_timing.py` measures where disagreement occurs, and `cursormean_media.py` renders the replay. Using Reward’s average penalty throughout kept 180/180 empty games and solved 188/360 obstacle games at 100k, versus 195 with the click discount. Neither schedule met the threshold for a lasting advantage. The click discount led by 36 obstacle wins at 50k and finished with 46 forced detours versus 36 for the constant penalty. Equal mean coefficients gave different weighted losses. On Reward’s own forecasts, using the actual schedule added 21% more loss than a constant 0.571546 would have.

## vm-00431 · Can a teacher and student learn together from random weights?

[Report](../00431-cold-teachers/README.md). Use `cursorcold_train.py` with `--phase demos`, then `--phase play` for each of Control, Mean, Ramp and Reward. Draw a fresh seed-23301 predictor and use only the vm-00423 demonstration stream with vm-00222 vision. Pass each student, teacher and Adam state forward. Mean uses a disagreement weight of 0.571546 and Ramp builds up to it over the first 20k demonstrations. Reward uses 0.1 on confirmed hits and the next three updates and 1 otherwise. Use `cursorcold_verify.py` and `cursorcold_eval.py` on both phases. `cursorcold_scores.py` and `cursorcold_media.py` produce the comparisons. The students with moving teachers solved fewer two-target games after demonstrations but kept more of those wins through play. Ramp finished with 86 of 180 two-target games and 71 of 360 obstacle games, versus 5 and 44 without a teacher. Of 83 games both had solved before play, Ramp kept 46 and Control kept 3. No student reached the 144-game target. This was one random draw. The results support using a teacher to slow forgetting once the student can play. The strongest student after demonstrations had no teacher, and even that student missed the 144-game target. The schedules affected both acquisition and retention, so this run cannot tell us when to introduce the teacher. Differences between Reward and the other schedules also combine the timing and the total strength of the penalty.

## vm-00432 · Longer practice and autonomous play

[Report](../00432-long-teachers/README.md). Use the archived vm-00431 demonstration checkpoint for each arm. `cursorstretch_examples.py` continues the seeded stream and verifies its first 100k examples. `cursorstretch_train.py` uses `--phase demos` to finish practice at 500k and `--phase play` for the next 500k decisions. The original teacher, optimizer and clock carry through both boundaries. Keep the full recording for `cursorstretch_verify.py`, which checks the action stream and samples the optimizer updates. `cursorstretch_eval.py` tests students and teachers, `cursorstretch_scores.py` counts lost, new and recovered wins by layout, and `cursorstretch_media.py` builds a replay with the unassisted tests and actual play. All four students solved 180 of 180 two-target games after 500k demonstrations. After 500k more decisions with continued learning, Ramp retained 176, Reward 170, Mean 168 and the student without a teacher only 3. Ramp succeeded on 92.0% of live attempts overall, rising from 90.4% in the first 100k to 92.4% in the last 100k. Mean led unassisted obstacle tests at 166 of 360. Ramp solved all 72 horizontal forced detours and none of the 72 vertical ones in the final unassisted test. One shared seed and the same open boards limit generalization. Student behavior changes the stream of future training examples, so we cannot attribute the differences in play to teacher strength alone. The original two-target test saturated during practice. Retention on those boards says little about routing around a new obstacle, and the very low paired scores leave anticipation unresolved.

## vm-00433 · Vertical detours on familiar and reserved layouts

[Report](../00433-detour-context/README.md). Use `cursorfork_inputs.py` on the vm-00432 play streams to recover the lighting and history of resolved detours. It also constructs four matched contexts per possible layout. `cursorfork_eval.py` compares reset and post-click frames with the visit rule on or off. The students are frozen. `cursorfork_verify.py` independently replays the commands and checks samples on CPU. `cursorfork_scores.py` pairs outcomes, including the one-cell obstacle shift. `cursorfork_media.py` builds the comparison, chart and video.

Ramp won 1,403 of 1,747 familiar vertical starts regardless of the two switches. With reset and no visits, a one-cell shift toward the cursor changed wins from 1 to 152 of 192, with no losses. Mean rose from 20 to 92. All 336 eligible combinations had occurred during each student's play. The shift changes exposure and geometry together. Histories and lighting are reused. These are matched probes of two students, with no independent training replicas.

## vm-00434 · Mild sampling during continued play

[Report](../00434-soft-ramp/README.md). The input archives are vm-00222, vm-00432 and vm-00433. Use `cursorsoft_pilot.py` for frozen Ramp and Mean with four shared action sequences on the post-click grid. `cursorsoft_train.py --arm Greedy` and `--arm Mild` resume the same Ramp student, teacher, Adam state and simulator after 500k demonstrations and 500k decisions. Each continues for 100k decisions. Preserve the inherited visit history and use a non-default CUDA stream for graph capture. `cursorsoft_eval.py --follow` reads checkpoints as they appear. It runs all original tests and the final matched grid with sampling disabled. `cursorsoft_verify.py` checks the simulation and controls, with `--pilot` for the initial grid or `--gpu` for the optimizer checks. `cursorsoft_scores.py`, `cursorsoft_margins.py` and `cursorsoft_media.py` build scores, probability diagnostics and replays.

Sampling uses softmax on the visit-adjusted square brightness divided by 0.01. On frozen reserved vertical tests with visits, Ramp rose from 88 to 102 of 1,152 while Mean fell from 368 to 349. During continued learning only 44 of 100k Mild commands differed from that student's greedy decision. Mild and Greedy solved one vertical detour each at 75k. At 100k Mild won two with a common target and obstacle and Greedy won one. Mild retained 174 of 180 two-target games and Greedy 176. Live rates were 92.32% and 92.64% respectively. Both used a moving teacher. No inference about the teacher's causal role follows from this comparison.

The [dream proposal](../00434-soft-ramp/README.md#proposed-follow-up--simulator-checked-dreams) uses imagined training boards, model-proposed commands and simulator outcomes. Each branch gets its own copy of the history and the same remaining move budget. First count rescues against an ordinary continuation with learning frozen. Then consider spending matched updates on successful simulated transitions versus additional practice on real transitions. No reserved combinations, hand-coded detours or synthetic next-board targets. Dream training is pending.

## vm-00435 · Double Ramp at 500k and continue demonstrations

[Report](../00435-grown-practice/README.md). `cursorgrow_examples.py` regenerates a million scripted decisions, with the exact vm-00432 first half. `cursorgrow_train.py` inserts six identity blocks using `deepgrowth.extend` immediately before the final normalization in both the student and its moving teacher. Use the vm-00432 demonstration checkpoint, before autonomous training. Keep the moving teacher's own original weights. Adam moments and ages are vectors, including inherited ages of 500k and fresh ages of zero. Both groups learn at 0.00003. Only the added output projections can change inside new blocks on the first update.

`cursorgrow_eval.py --follow` loads 17 student checkpoints and the teacher at growth and the end. `cursorgrow_verify.py` replays the demonstrations and tests, with `--gpu` for sampled updates. `cursorgrow_scores.py` tracks matched outcomes and paths. `cursorgrow_media.py` and `cursorgrow_layouts.py` make the replay, chart, video and [layout explorer](/home/user/data/research/visual-motor-agent/exp_00435/layouts.html).

The student kept every one of the 180 shortest two-target solutions. It fell from 48 to 36 obstacle wins at the lowest check and recovered six original wins to finish at 42 of 360. The moving teacher went from 52 to 36. Neither solved a straight-line detour. The extra 500k demonstrations added just 152 distinct starting layouts. The whole sequence covered 20,289 of 20,291 eligible starts and all 20,291 as decision inputs. Blocking the horizontal-first route is excluded during practice. The separate vm-00432 autonomous stream saw 25,907 of 40,392 eligible starts, including all 336 eligible straight-line detours. Its data and learning rate differ from practice. A six-block matched continuation is still needed to isolate growth.

## vm-00436 · Action quality outlasts the imagined board

[Report](../00436-dream-horizon/README.md) · [Reproduce](../00436-dream-horizon/Makefile)

Use `make run` to roll the final vm-00435 Ramp student forward without real feedback. `eval` carries two predicted codes into the next six-code context, `verify` independently checks command pixels, simulator paths and tile labels, `scores` measures scene accuracy and click success, `motion` tests cursor location with static scenery supplied and shortest paths, and `media` compares real and imagined boards. Score through the move before the first successful click, since a new target could appear next.

Sharp templates failed on every reconstructed start. Position-specific templates from frozen vision recovered 987/996 real starts, 609/996 first forecasts and only 22/876 uninterrupted pairs. Supplying the original target and obstacle lets us recover the cursor reliably for one decision on open boards and familiar clear routes. On those two sets, four consecutive commands still followed a shortest path at the 90% cutoff. Forced detours failed every cutoff. A policy can issue useful commands while its visible scene drifts. The model chooses the moves itself, so a test of alternative actions needs action conditioning.

## vm-00437 · Crisp cursor boards and denoising

[Report](../00437-board-vision/README.md) · [Reproduce](../00437-board-vision/Makefile)

Use `boardvision_eval.load(out, "Denoise", 20000, device)` for board-only visual round trips. The four-frame code is still 64×4×4. The old predictors continue to use `shared_vision.load`. Swapping in the fine-tuned pair changes the meaning of the codes and needs separate validation. Use `make media` to compare checkpoints, lighting and noise and `make moves` for the archived two-target game at individual-frame resolution.

At σ 50 Denoise recovered all positions in every frame on 1,223/1,224 clips and all 612 commands. Raw noisy inputs already passed the sharp tile reader on 1,211 clips, while edge error fell from 46.18 to 5.23 with Denoise. The random patterns within lit squares were harder. Stronger noise at σ 75 gave more exact clips at 12k than at 20k. The denoising targets still repeated the board four times. Compression across real consecutive moves needs to be tested separately.

## vm-00438 · Repeated reconstruction can turn obstacles into crosses

[Report](../00438-vision-loop/README.md) · [Reproduce](../00438-vision-loop/Makefile)

Use `make run` with the vm-00437 archive. The Denoise encoder receives every decoded four-frame clip directly, with normal 8-bit rounding. No extra noise enters after the start. The traces record all 1,000 passes. `scores` summarizes drift and retention. `objects` counts tile changes by class.

After 1,000 passes the original obstacle looked like a cursor in 494/864 clean-start clips and 501/864 noisy-start clips. Object accuracy stayed high without obstacles. Most losses occurred in the first ten passes. Tiny changes late in the loop can coexist with a persistently wrong scene. A single noisy-image restoration test cannot measure this failure. The latent-only Transformer loop is a different feedback path.

## vm-00439 · Command lighting and board stability

[Report](../00439-many-obstacles/README.md) · [Viewer](/home/user/data/research/visual-motor-agent/exp_00439/comparison.html) · [Video](/home/user/data/research/visual-motor-agent/exp_00439/videos/forecast.mp4)

Use the task Makefile with a fresh `OUT` and the vm-00222 and vm-00437 archives. `manyblocks_eval.load` loads the new board vision. `manyblocks_lights.py --out <folder>` breaks down the 1,000-pass traces by whether the command strip is lit. The viewer compares Prior and Once at σ 0, 12 and 25, with feedback recorded at 0 and 25.

Training one pass on 0–10 obstacles at σ 0–25 for 40k steps improved overall retention. From a noisy start, the new model kept all 792 unlit boards correct throughout, while only 421/792 lit boards were correct at the end. The old model kept 426 unlit and 381 lit boards. Check sparse boards separately. With zero obstacles, even the new model lost more boards than the old one. Every raw input already passed the object test, so inspect edge error and repeated feedback too. Command accuracy alone can hide board corruption. Existing Transformers still use their original vision.

## vm-00440 · Solid and speckled commands

[Report](../00440-command-texture/README.md) · [Viewer](/home/user/data/research/visual-motor-agent/exp_00440/comparison.html) · [Video](/home/user/data/research/visual-motor-agent/exp_00440/videos/forecast.mp4)

Use `make test run` with a fresh `OUT` and the vm-00439 archive as `PARENT`. The input generator reuses the original lit noise field before clipping in every condition. The new noisy Off group therefore differs from vm-00439. The viewer includes the initial inputs and seven saved passes. Layout 37 with zero obstacles shows how the Up square changes while the cursor disappears.

Uniform starts with the active square filled at 181, close to the speckled mean of 180.75. The frozen model recreates speckles within a few passes. At pass 1,000 Uniform kept 462/792 clean and 445/792 noisy boards correct. Speckled kept 469 and 421. All commands stayed readable. Applying a solid square only on input cannot establish what happens if its pixels stay uniform on every pass. A follow-up could flatten each output square to its own mean before feedback, scoring the output first.

## vm-00441 · Averaging each command square before feedback

[Report](../00441-flat-feedback/README.md) · [Viewer](/home/user/data/research/visual-motor-agent/exp_00441/comparison.html) · [Video](/home/user/data/research/visual-motor-agent/exp_00441/videos/forecast.mp4)

Use `make test run` with a fresh `OUT`, vm-00439 weights in `PARENT` and the vm-00440 archive in `CONTROL`. Run `flatstrip_failures.py --out <folder>` for the layout breakdown. The optional feedback transform in `visionloop.loop` is applied between passes only. Score the raw outputs first. `flatstrip.flatten_squares` averages all five squares separately in each frame, preserving the model's predicted brightness to the nearest integer.

For speckled commands, 1,000-pass accuracy improved from 469/792 clean and 421/792 noisy to 784/792 in both cases. All lit starts failed on the same eight variations of layout 14. A second cursor appeared inside the ring while the real cursor remained in place. The method still missed 99% by one board. Test other command and position combinations before generalizing from these nested layouts. The transform uses known game coordinates. It has only been tested in frozen image reconstruction.

## vm-00442 · Training through the feedback loop

[Report](../00442-two-pass-vision/README.md) · [Cursor-only repeat plan](cursor-repeat-plan.md)

Use the same training schedule and examples as vm-00439. The second pass receives rounded 8-bit reconstructions, with a straight-through gradient through rounding. One update minimizes the mean of the two losses against the clean target. At test time the model receives ordinary rounded outputs and no command corrections.

With speckled commands, 756 clean and 753 noisy boards out of 792 stayed correct through all 1,000 passes. One-pass training kept 459 and 413 correct throughout. Manual averaging on that earlier model kept 784 with either start. Twice recovered all eight layout 14 failures, but six clean and two noisy clips lost the correct command at some point. All eight started with Left. Vary the command on the same layouts before attributing this to the action. Static feedback does not test prediction of moves.

For a new vision model, train a fresh predictor from the same random weights for each comparison and re-encode the demonstration stream. Use the cursor-only plan above to test real play, predicted boards and imagined sequences on the same saved checkpoints.

## vm-00443 · Ten training passes or fresh noise on the second

[Report](../00443-pass-depth/README.md) · [Example clip](/home/user/data/research/visual-motor-agent/exp_00443/images/clip.png)

Noisy trains through two reconstructions and uses a fresh per-clip scale and fresh per-pixel Gaussian draws before the second. Both losses aim at the original clean pixels. The four frames keep one board and one command, with different speckle patterns. On standard speckled clips 782/792 boards survived 1,000 unmodified passes at each initial noise level. All intended commands stayed brightest. Five Left clips at σ 25 fell below the brightness threshold. A solid initial command regressed relative to vm442.

Ten trains through ten reconstructions with only the first input corrupted. At 40k it preserved 420 boards at pass one and 414 at the end, clean or noisy. The 6k model did better over the first ten feedback passes, then the training loss repeatedly spiked. For the next moving-clip study use the best uninterrupted joint score on the weaker of the two ordinary command conditions. Do not average command predictions across time when the four actions differ.

## vm-00444 · Four successive moves in one visual code

[Report](../00444-moving-board/README.md) · [Compare the clips](/home/user/data/research/visual-motor-agent/exp_00444/comparison.html) · [Moving weights](/home/user/data/research/visual-motor-agent/exp_00444/Moving/vision_40000.pt)

Start from vm222 and use the two-pass denoising recipe selected in vm443. Draw fresh noise on both passes with σ from 0 to 25. Each of the four frames shows the board after a legal action, including the target and obstacle changes after a click. Show the corresponding command square on each frame for half the clips and leave the strip dark for the other half. One 64 × 4 × 4 code holds the entire sequence. Read the commands separately in temporal order.

The static model reconstructed zero complete moving clips. The moving model recovered every object and command on 792/792 clips at both noise levels by the 20k checkpoint. The 40k checkpoint reduced pixel error further. With commands lit, 656 clean and 639 noisy clips stayed correct throughout 1,000 reconstructions. A target change between visible frames accounted for most failures. These tests cover 72 paths with 11 obstacle counts and one training seed.

For future prediction, freeze the moving weights and score each of the four horizons separately. Score the decision to click separately from the randomly drawn target that follows it. This experiment only reconstructed observed sequences.

## vm-00445 · Predict eight full frames and execute one move

[Report](../00445-eight-moves/README.md) · [View the rolling forecast](/home/user/data/research/visual-motor-agent/exp_00445/comparison.html)

Use eight.py and eight_train.py with frozen Moving from vm444. Each frame combines one executed command and the resulting board. Six visual codes hold 24 observations. Two predicted codes decode to eight full command and board frames. Execute the brightest square of the first frame. At tick eight the first complete target is available. Recompute its forecast with current weights for the gradient, then slide the window one frame each tick. Save original live forecasts before acting. Keep eight_eval.py frozen tests separate from eight_live.py scores of issued forecasts. Run eight_verify.py for CPU verification and eight_replay.py for both GPU prefixes.

After 100k observations, 145/180 warm clear games ended in clicks, versus 74/180 from a still start and 7/144 detours. Only 29/180 next boards were exact with history. With feedback and learning at 0.000003 the last click was at tick 1,602, followed eventually by 10,139 consecutive Right choices through tick 12,000. Warm success dropped to 14/180. Compare unchanged boards and changed ones separately. The next useful control would freeze learning during play.

## vm-00446 · Wan 2.1 video reconstruction

[Report](../00446-wan-vision/README.md) · [View the frames](/home/user/data/research/visual-motor-agent/exp_00446/comparison.html)

Use the Makefile to load the frozen Wan 2.1 video VAE alone. The separate dependency directory avoids changing the project GPU environment. The cached checkpoint lives under `~/data/research/visual-motor-agent/wan-2.1-0fad780a/vae`. Use one clean initial frame and groups of four scored frames. Wan carries context across codes and stores 16 × 8 × 8 values per step. Moving independently encodes each group as 64 × 4 × 4. Keep each predictor with its original codec.

On 180 observed continuations, Wan preserved all 1,440 command signals and the reader found the cursor in the right cell in 106 frames. Moving preserved all 1,440 cursor locations. Whole clips with all eight boards and commands correct were 0/180 and 178/180 respectively. Use Moving for 64 × 64 game observations. Reconstructing supplied sequences does not test forecasting.

## vm-00447 · Longer demonstrations and frozen play

[Report](../00447-frozen-eight/README.md) · [Viewer](/home/user/data/research/visual-motor-agent/exp_00447/comparison.html) · [Video](/home/user/data/research/visual-motor-agent/exp_00447/videos/forecast.mp4). In the experiment folder use `make test run OUT=/tmp/vm447-copy` with a fresh folder, then `make replay OUT=/tmp/vm447-copy`. Keep the vm444 and vm445 archives. The frozen 500k [weights](/home/user/data/research/visual-motor-agent/exp_00447/demo/weights/500000.npy) use vm444 Moving, the same six-block W192 predictor and the 24-to-eight observation format.

`eightlong_train.py` resumes Adam at update 99,993, checks every prior observation, keeps the seven pending windows and trains once per tick through update 499,993 at 0.00003. `eightlong_eval.py` checks the same 504 starts every 50k, beginning at 100k. At 500k the agent clicked 153/180 reset, 177/180 warm and 16/144 forced detours. Its first simultaneous forecast on moving starts got 141/180 first boards and 117/161 complete move and board pairs, up from 29 and 4.

`eightlong_play.py` and `eightlong_control.py` compare 12k actions per run. The 100k agent clicked 679 times frozen against 80 with updates in vm445. The 500k agent clicked 949 times frozen, including 72 in the final 1k. It predicted 3,045/5,746 changed boards correctly and 0/4,778 unchanged boards. Forced detours in autonomous play scored 0/69. During live inference keep vm445's predictor parameter flag inside `no_grad` to match its rounding exactly. Both frozen runs use no optimizer. Forecasts first differ between learning and frozen at 100k on tick 9, moves on tick 50. Later layouts depend on actions, and only the 100k pair isolates the learning switch. There is one seed and no 500k learning arm.

`eightlong_routes.py` classifies already completed targets by whether the demonstration path was blocked. Keep real play, matched starts and simulated proposed commands separate. Exclude the board at and after a scene refresh. `eightlong_verify.py` checks trajectories and CPU forecasts. `eightlong_replay.py` checks the first and last 500 training updates and both entire frozen games on GPU. `eightlong_media.py` builds the viewer, figure and video.

## vm-00448 · Eight optimal maze moves

[Report](../00448-maze-moves/README.md) · [Viewer](/home/user/data/research/visual-motor-agent/exp_00448/comparison.html) · [Video](/home/user/data/research/visual-motor-agent/exp_00448/videos/forecast.mp4) · [Weights](/home/user/data/research/visual-motor-agent/exp_00448/demo/weights/1000000.npy). After 500k more training ticks on mazes, one Transformer predicted eight consecutive shortest-path moves on 43/288 unseen mazes, compared with 0 before. With real feedback and learning off it clicked 228/288 targets, compared with 1 before maze training. With no feedback, 119/288 four-move plans were optimal and 0/288 eight-move forecasts also drew every board correctly. It solved 178/180 old clear routes with a moving history, versus 177 before. Replanning produced eight optimal moves on 192/288 starts. Matching the original teacher’s first two moves and boards fell from 117/161 to 13/161 on old clear routes. One seed.

Run `make test run OUT=/tmp/vm448-copy` in the experiment folder, then `make replay OUT=/tmp/vm448-copy`. Keep vm444, vm445 and vm447. `mazecursor.py` builds routes with 6–10 walls, 8–20 moves and one blocked attempt per group of ten demonstrations. `mazecursor_train.py` continues the same vm447 Transformer, Adam state and frozen vision from the 500k demonstration checkpoint. `mazecursor_data.py` counts 235,385/500,000 uninterrupted eight-board targets, up from 5,295/499,993.

`mazecursor_eval.py` measures any shortest route separately from teacher agreement, board accuracy, autonomous play and immediate recovery. Recovery means a single optimal decision from a fixed history ending at a blocked movement. At 1M this scored 214/288 compared with 95/288 before training. The 32-decision maze budget differs from the 12-decision old tests. `mazecursor_choices.py` compares the initial eight-move plan to the moves actually executed. `mazecursor_verify.py` independently checks the streams and scores, `mazecursor_replay.py` regenerates the stream and checks the first and last 500 updates, and `mazecursor_media.py` produces the viewer, figure and video.

## vm-00449 · Frozen temperature sweep

[Report](../00449-maze-temperature/README.md) · [Viewer](/home/user/data/research/visual-motor-agent/exp_00449/comparison.html) · [Video](/home/user/data/research/visual-motor-agent/exp_00449/videos/forecast.mp4). At T = 0.05 the frozen 1M Transformer solved 10,038 of 12,000 mazes versus 9,805 for greedy play. On the reserved half it solved 105 more mazes, but completed 290 fewer by a shortest route. Eight optimal moves from the start fell from 7,871 to 7,347 on the full set. The best temperature depends on whether finishing or taking a shortest path matters more.

From the experiment folder use `make test run OUT=/tmp/vm449-copy` with the vm444 and vm448 archives. `mazetemp.py` reserves 12,000 new starts, identical lamp sequences and uniform draws across greedy and T = 0.01, 0.025, 0.05, 0.075, 0.10, 0.15. Sample the first frame’s normalized lamp means. `mazetemp_eval.py` shares identical prefixes and caches four-frame codes. No weight updates or attention changes. `mazetemp_scores.py` ranks positive temperatures on 2,000 games per distance band and compares the winner with greedy on another 2,000 per band. The reserved click gain was 1.75 percentage points (95% paired interval 0.94 to 2.56). One checkpoint, one draw per decision. `mazetemp_verify.py` replays the simulator and checks CPU inference. `mazetemp_forward.py` compares full and cached GPU inference on 168 sampled decisions. `mazetemp_media.py` builds the viewer, figure and video.

## vm-00450 · A command and its result in separate frames

[Report](../00450-paired-vision/README.md) · [Viewer](/home/user/data/research/visual-motor-agent/exp_00450/comparison.html) · [Video](/home/user/data/research/visual-motor-agent/exp_00450/videos/forecast.mp4). The frozen vm444 Moving codec failed the 99% criterion. Both frames were readable for only 269/1,440 first pairs in aligned four-frame groups and 0/1,440 shifted. The old board passed on 1,440 aligned and zero shifted command frames. The new board passed on 269 aligned and 1,440 shifted result frames. Every intervention light was identifiable. The tile reader lost cursors, including on unchanged boards.

Use `make test run OUT=/tmp/vm450-copy` with vm444. `paired.py` rebuilds twelve pairs of real history from vm448’s held generator, tries each command twice, then resumes shortest moves. The same lamp pixels stay on both halves of a pair. `pairedvision.py` decodes the eight frames twice, starting a group at the command or ending it there. The shifted version uses three actual preceding frames and the next command for padding. `pairedvision_verify.py` checks the history, simulator, raw pixels, scores, object failures and sample CPU reads. `pairedvision_media.py` compares the two reconstructions. The pass flag records the experimental result separately from the success of the verification.

## vm-00451 · Adapted vision for paired movements

[Report](../00451-paired-vision-tuning/README.md) · [Viewer](/home/user/data/research/visual-motor-agent/exp_00451/comparison.html) · [Video](/home/user/data/research/visual-motor-agent/exp_00451/videos/forecast.mp4). On vm450’s exact inputs the 20k endpoint preserved both frames of 1,440/1,440 first pairs at both alignments. All eight frames were readable for every branch. The checks read the brightest command and all 36 tile classes. The model received complete images to reconstruct.

Use `make test run OUT=/tmp/vm451-copy` with the vm444 and vm450 archives. `pair_stream.py` builds continuous 6–10 wall mazes excluding 899 held patterns. A hit reveals a new layout. Other decisions have a configurable chance of sampling uniformly from all five commands. `pairadapt.py` starts with vm444 Moving and a fresh optimizer. It uses 40% exploration off target, 20k batches of 48 clips with both pair alignments and two noisy passes. Freeze `vision_20000.pt` for prediction. `pairadapt_eval.py` reuses the vm450 cases, `pairadapt_verify.py` checks the stream, optimization and reconstruction, and `pairadapt_media.py` compares identical source pixels. One seed and one set of held mazes. Performance on other temporal formats is unknown.

## vm-00452 · One Transformer for choosing moves and predicting consequences

[Report](../00452-paired-moves/README.md) · [Viewer](/home/user/data/research/visual-motor-agent/exp_00452/comparison.html) · [Video](/home/user/data/research/visual-motor-agent/exp_00452/videos/forecast.mp4). Train a fresh predictor using vm451 vision, keeping that codec frozen. Predict a command from the previous 24 frames. Put any command on the real board, advance by one frame and predict again. The current image alone cannot reliably distinguish the two phases. The model gets the entire recent sequence. For imagination, preserve the prediction’s board pixels and restore the executed lamp over them. Four boards were correct on 246/288 teacher sequences and 219/288 self-selected sequences after 500k movements. The first eight-frame prediction on its own gave zero complete four-board sequences. Real feedback gave 243/288 clicks, 181 on shortest routes.

From the experiment folder use `make test run OUT=/tmp/vm452-copy` with vm451, followed by `make replay OUT=/tmp/vm452-copy`. `pairedbase.py` checks both initial weight sets. `paired_train.py` uses two histories per Adam update and stops a forecast’s supervision before a random action or scene change. Sample commands uniformly on 20% of off-target steps. A supplied exploratory command gets its consequence supervised. Weight the first predicted frame fourfold in the pixel loss and use only fully supervised groups in the code loss. `paired_eval.py` evaluates all five commands and navigation. `paired_check.py` audits training and replays the ends. `paired_verify.py` checks the simulator, scores and CPU forecasts. `paired_media.py` renders the viewer. `paired_response.py`, `paired_contrast.py` and `paired_contacts.py` analyze saved predictions. Only 27/288 starts got every action right. Read collisions separately from actual movement. Internal walls scored 49/387 versus 132/203 at the board edge. A faint or duplicate cursor can fail the full-board test even when its strongest mark is in the right place.

## vm-00453 · More wall attempts and real stationary results

[Report](../00453-wall-moves/README.md) · [Two consecutive collisions](/home/user/data/research/visual-motor-agent/exp_00453/comparison.html#train/2/2) · [Video](/home/user/data/research/visual-motor-agent/exp_00453/videos/forecast.mp4)

At 1M the model predicted 363/387 internal collisions and 507/562 legal moves correctly, up from 49 and 479 at 500k. It solved 285/288 mazes with real feedback. The policy still tried internal walls 100 times in 11 games. It drew all 100 stationary outcomes correctly, including every one of the 18 immediate repeats. The three unsolved games all ended with at least 16 consecutive attempts into walls. The decision rule chooses the brightest command before asking for its outcome. Even a correct prediction that the cursor will stay put cannot veto that choice.

Use `make test run OUT=/tmp/vm453-copy` followed by `make replay OUT=/tmp/vm453-copy` with vm451 and vm452. `wallpair_train.py` restores Adam and the latest 16 movements. It samples a wall on 25% of eligible decisions and masks random choices from imitation. Always teach the supplied move’s real outcome. `wallpair_audit.py` checks the stream, `wallpair_replay.py` checks both ends of training and `wallpair_eval.py` repeats vm452’s tests. `wallpair_distinguish.py` checks both a wall and an open direction on the same board. `wallpair_media.py` includes real examples from training. One continuation changes exposure and duration together. Open moves initially got worse before recovering.

## vm-00454 · Long dreams from paired movements

[Report](../00454-long-dreams/README.md) · [Viewer](/home/user/data/research/visual-motor-agent/exp_00454/comparison.html) · [Video](/home/user/data/research/visual-motor-agent/exp_00454/videos/forecast.mp4)

At 1M, all 32 imagined boards stayed correct on 67/288 legal walks and 107/288 routes with eight wall attempts. At 500k the counts were 29 and 2. With its own commands and imagined feedback the later model solved 278/288 mazes, including 252 with every preceding board correct. The first collision shows the biggest difference. Given correct boards up to the first attempt, the older model held the cursor in place on 133/248 routes. The later one did so on 268/269. It then drew the next legal move correctly on all 268. On the 236 shared starts still correct before this attempt, 108 changed from a failure to a success and none changed in the opposite direction.

Use `make test run OUT=/tmp/vm454-copy` with vm451 and vm453. `longdream.py` keeps each raw predicted board and restores the issued light. Fixed scripts require one result forecast per movement. Free play needs a command forecast as well. `longdream_scores.py` counts consecutive correct boards separately from single steps. `longdream_verify.py` reconstructs scripts, histories, scores and sampled CPU forecasts. `longdream_contacts.py` separates contact from the next open step, and `longdream_media.py` shows 144 starts. All counts use 288. We shifted 45 of 2,304 wall attempts by one decision where exact timing was impossible. A real click ends a free trial, so only timeouts can score 32 consecutive boards.

## vm-00455 · Enlarged cursor with Wan

[Report](../00455-wan-cursor/README.md) · [Compare sizes](/home/user/data/research/visual-motor-agent/exp_00455/comparison.html) · [Video](/home/user/data/research/visual-motor-agent/exp_00455/videos/forecast.mp4)

A wider cross made Wan’s restored cursor easier to spot in some frames. Strict location accuracy rose from 106 to 314 of 1,440 frames, mostly on the target. Neither size preserved a complete eight-move sequence out of 180. When the cursor and target were separate, 1,029/1,149 restored large cursors read as obstacle tiles. Forcing a single location gave nearly identical results for both sizes.

Use `make test run OUT=/tmp/vm455-copy` and `make replay OUT=/tmp/vm455-copy` with the cached Wan VAE, isolated dependencies and vm446. `wancursor.py` enlarges both the anchor and the films. `wancursor_scores.py` matches each shape to its clean templates. `wancursor_verify.py` checks inputs and scores, `wancursor_confusion.py` counts misclassified cells and `wancursor_media.py` builds the gallery. A visible mark can look like a square after decoding. Read the obstacle false positives and the overlap split alongside cursor accuracy.

## vm-00456 · Scaling whole images before Wan reconstruction

[Report](../00456-wan-scale/README.md) · [Native and pooled images](/home/user/data/research/visual-motor-agent/exp_00456/comparison.html) · [Video](/home/user/data/research/visual-motor-agent/exp_00456/videos/forecast.mp4)

At 256 × 256, frozen Wan 2.1 restored the correct board and command on all 5,760 clean frames. At this size each code held 16 times as many values as at 64 × 64. The last eight boards and commands were all correct on 0/180 clips at 64, 5/180 at 128 and 180/180 at 256. This was reconstruction of supplied images. The original cross had the same proportions at all sizes. At 128 the best location was right in 1,430/1,440 frames but only 906 crosses were recognizable under the usual templates. At 256 the cross was readable on all 291 frames where it overlapped the ring.

Use `make test run OUT=/tmp/vm456-copy` followed by `make replay OUT=/tmp/vm456-copy` with the vm446 archive, frozen Wan weights and isolated dependencies. `wanscale.py` replicates whole pixels and checks the VAE and latent shapes. `wanscale_scores.py` averages aligned pixel blocks before the standard readout. `wanscale_verify.py` rebuilds inputs and checks every score. `wanscale_native.py` compares full-resolution output with enlarged templates directly. `wanscale_media.py` provides the viewer. The readout changed one tile at 128 and no complete-clip results. Each spatial code at 256 contains 16,384 values. The current Transformer would need an interface for that representation.

## vm-00457 · Wan at 192 pixels

[Report](../00457-wan-middle/README.md) · [Compare](/home/user/data/research/visual-motor-agent/exp_00457/comparison.html) · [Video](/home/user/data/research/visual-motor-agent/exp_00457/videos/forecast.mp4)

At 192 × 192, frozen Wan restored all eight boards and commands on 121/180 cursor clips. At 256 it restored 180/180. The 192 version used 43.75% fewer latent values and preserved 1,374/1,440 cursor positions. The 99% target requires 179. These are reconstructions of supplied frames. A recovered location under forced choice can still lack a recognizable cross.

Use the vm457 Makefile. `wanscale.py --size 192` takes one 33-frame clip at a time. Give `--previous` the vm456 directory in `wanscale_scores.py`, `wanscale_verify.py` and `wanscale_native.py` to include 192, with 64 from vm446 and 128 and 256 from vm456. Without this option the old three-size checks still work. `wanmiddle_media.py` provides a four-size comparison. A 3 × 3 copy of each pixel costs nine times the original latent values. Reserved memory includes live tensors. Allow headroom for unused cache and CUDA overhead.

## vm-00458 · Wan on Discs and GPU memory

[Report](../00458-wan-discs/README.md) · [Compare](/home/user/data/research/visual-motor-agent/exp_00458/comparison.html) · [Video](/home/user/data/research/visual-motor-agent/exp_00458/videos/forecast.mp4)

The reader located all 5,760 disc centers within two pixels in Wan’s 128 × 128 reconstructions. At 192, all were exact. The 192 run used 10.29 GiB peak active memory and 19.96 GiB for the process at the final reading. At 256 the edge contrast was 93.8% of the original. The 128 process used 10.43 GiB at the final reading. Reservations include live tensors. The process figure is a snapshot, and failed allocation requests at 256 do not count toward the measured peaks. The 484.06 MiB model weights are a small part of the cost at the larger sizes.

Use the vm458 Makefile with a fresh `OUT`. `wandiscs.py` builds 45 clips from each open recording. `make reconstruct` launches a new process per size with one 33-frame clip at a time. `--size` selects a side and `--replay` checks the first and last clips at that side. `wandiscs_scores.py` measures position, edges and motion against the real images. Its `--size` option prints one interim record without writing scores. `wandiscs_verify.py` independently regenerates the source and checks all four reconstructions. `wandiscs_media.py` makes the viewer, figure and video. Read the exact centers and motion errors alongside the two-pixel count. Even copying the previous frame gets 5,721/5,760 within two pixels.

## vm-00459 · Can imagining a standstill stop a wall loop?

[Report](../00459-maze-veto/README.md) · [Inspect](/home/user/data/research/visual-motor-agent/exp_00459/comparison.html) · [Video](/home/user/data/research/visual-motor-agent/exp_00459/videos/forecast.mp4)

The one-veto rule rescued one maze, raising successful clicks from 285 to 286 of 288. Shortest solutions fell from 236 to 233. Internal collisions fell from 100 to 61, but the substitute still often failed to move.

Use the vm459 Makefile and `mazeplan.py --experiment 459` with vm453 and vm451. `mazeplan_verify.py` checks simulator trajectories, rankings and sampled neural forecasts. `mazeplan_cases.py` reads saved timeouts and `mazeplan_media.py` displays branches. Greedy takes the brightest of the five command squares. The veto rule tests that command once. If it is a direction and the forecast shows the cursor staying put, it takes the second brightest command instead. Clicks and unreadable cursor forecasts pass through. The replacement is executed even if its own forecast predicts a stall. Ties use Up, Down, Left, Right, Click order.

## vm-00460 · What if we check every command?

[Report](../00460-maze-five/README.md) · [Inspect](/home/user/data/research/visual-motor-agent/exp_00460/comparison.html) · [Video](/home/user/data/research/visual-motor-agent/exp_00460/videos/forecast.mp4)

Checking five outcomes eliminated blocked moves and missed clicks. The agent solved 285 of 288 mazes, one fewer than with a single veto. It finished 227 by a shortest route, down from 233. Three trials kept moving until time ran out.

Use the vm460 Makefile and `mazeplan.py --experiment 460` with vm453 and vm451. `mazeplan_verify.py` checks simulator trajectories, rankings and sampled neural forecasts. `mazeplan_cases.py` reads saved timeouts and `mazeplan_media.py` displays branches. The [single veto](../00459-maze-veto/README.md) replaces a predicted standstill with the second brightest command. The five-way rule predicts an outcome for every first command. It favors a click when the visible cursor overlaps the goal. Then it prefers a direction with predicted movement, an unreadable direction, and finally a predicted stall or a click away from the goal, in that order. Brightness and then command order break ties.

## vm-00461 · Does looking farther ahead improve the route?

[Report](../00461-maze-paths/README.md) · [Inspect](/home/user/data/research/visual-motor-agent/exp_00461/comparison.html) · [Video](/home/user/data/research/visual-motor-agent/exp_00461/videos/forecast.mp4)

Looking four and eight moves ahead reduced solves from 285 to 282 and 280 of 288. Shortest finishes fell from 227 to 220 and 213. The eight-step rule recovered all three one-step failures but lost eight other mazes.

Use the vm461 Makefile and `mazeplan.py --experiment 461` with vm453 and vm451. `mazeplan_verify.py` checks simulator trajectories, rankings and sampled neural forecasts. `mazeplan_cases.py` reads saved timeouts and `mazeplan_media.py` displays branches. For each possible first command, we simulate its result. In longer branches the brightest proposal from the imagined history determines each later action. The model gets its own raw output pixels back, with the current lamp texture reused for each new command. No future board or future lamp is available.

## vm-00462 · Can click rewards teach the model to rank imagined paths?

[Report](../00462-maze-value/README.md) · [Inspect](/home/user/data/research/visual-motor-agent/exp_00462/comparison.html) · [Video](/home/user/data/research/visual-motor-agent/exp_00462/videos/forecast.mp4)

A learned four-step score solved 286 of 288 mazes, up from 282 with the hand rule. It also made 92 unsuccessful clicks, up from three. It kept every previous solve and recovered four. Greedy alone solved 285 and had more shortest finishes, 236 versus 225.

Use the vm462 Makefile and `mazeplan.py --experiment 462` with vm453 and vm451. `mazeplan_verify.py` checks simulator trajectories, rankings and sampled neural forecasts. `mazeplan_cases.py` reads saved timeouts and `mazeplan_media.py` displays branches. Both rules use the [same four-step dreams](../00461-maze-paths/README.md). The original rule prefers earlier imagined successes and fewer stalls and unreadable moves. The new rule selects the branch with the highest estimated return relative to the five alternatives on that board. Both break ties by initial policy brightness, then by command order. We keep the Transformer and its encoder and decoder frozen.

`mazevalue.py` collects all five real returns for each of 1,024 starts and fits a fixed linear critic on 768. `mazevalue_verify.py` checks collection, fit and deployment. `mazevalue_cases.py` compares against greedy. Use vm452 as FIRST for excluding prior training mazes. The labels assume a greedy continuation after the first move. Actual deployment repeats the ranking at every turn.

## vm-00463 · Learning from self-chosen maze commands

[Report](../00463-live-maze/README.md) · [Video](/home/user/data/research/visual-motor-agent/exp_00463/videos/forecast.mp4)

Starting at vm453, the frozen arm clicked 718 targets and the learner clicked 172 in 12,000 decisions. The learner chose Up for the last 9,067 decisions. Frozen evaluations fell from 285/288 to zero. At the last checkpoint the model predicted 9,087/9,216 of its own outcomes correctly. Its choices were mostly blocked. Check supplied actions and actual navigation alongside the prediction score.

Use the vm463 Makefile with the vm451, vm452 and vm453 archives. `livemaze.py play` schedules new mazes, retains Adam at 0.00003 and learns from real results and executed commands. Both arms start with 24 unlit copies of the first board and keep history across resets. Learning starts after decision 17. `livemaze.py eval` tests all five retained checkpoints. `livemaze_scores.py` compares matched layouts and checkpoint skills. `livemaze_verify.py` verifies histories and offers GPU replay of the first and last 500 updates. `livemaze_media.py` renders three matched games. `livemaze_gallery.py` makes the offline replay from both saved lives. Different arrival times at each maze change the histories. Replacing a timed-out maze can reposition the cursor.

## vm-00464 · Moving teacher in live maze play

[Report](../00464-maze-teacher/README.md) · [Task 00479](../tasks/00479-maze-teacher.md). Clone vm453 at handover. The student alone plays the verified vm463 maze sequence at the original 0.00003 rate. The teacher follows 0.0001 of the way after each Adam step. Match the two full paired forecasts in codes and pixels with penalty 0.571546. Only the observed targets use reset masks. The original teacher in vm432 also tracked demonstrations and its student played at a lower rate.

In 12,000 decisions the student clicked 746 targets, compared with 718 frozen and 172 learning alone. The student solved all 288 open tests but fell from 363 to 342 correct internal wall predictions out of 387. The teacher solved 287 and got 368 walls right. Only the teacher met the full retention rule. The teacher still had 30.2% direct contribution from its initialization. Check longer runs and supplied wall moves separately from click counts.

Use the experiment Makefile with CONTROL pointing at vm463 and FIRST, PARENT and VISION at vm452, vm453 and vm451. Under dev, mazementor.py restores the two Transformers, runs the student and tests both models frozen. mazementor_scores.py compares shared maze prefixes and parameter changes. mazementor_verify.py and mazementor_replay.py check trajectories and both weight updates. mazementor_media.py and its HTML template align the three live players and show frozen routes separately.

## vm-00465 · Moving teacher through 60,000 decisions

[Report](../00465-long-mentor/README.md) · [Task 00480](../tasks/00480-long-mentor.md). Restore the vm464 student, teacher and Adam at 12k. The last maze is partway through. Rebuild the 24-frame policy history and 32 pending training frames from saved commands and boards, skip all prefix updates and resume at decision 12,001. Continue the vm463 schedule with the original layout exclusions. The first 12k are included in the trajectory. The learning arrays contain only the new 48k updates.

The student clicked 3,793 targets in 60,000 decisions. At 60k the student solved 287 of 288 open tests and the teacher solved 288. Correct wall predictions fell from 363 of 387 to 200 and 244 respectively. Legal move scores rose from 507 of 562 to 534 and 543. The direct initial teacher coefficient is 0.248% after 59,984 updates. Use the tests to measure retained knowledge.

The Makefile takes PREVIOUS for vm464 plus CONTROL, PARENT, FIRST and VISION for vm463, vm453, vm452 and vm451. Under dev, longmentor.py resumes training and tests both frozen models. longmentor_scores.py compares against the original probes. longmentor_verify.py and longmentor_replay.py check the stream, held scores and two 500-update segments. longmentor_media.py and its HTML template show selected live games, the frozen paths and the 387 supplied wall attempts.

## vm-00466 · Random directions during student play

[Report](../00466-random-directions/README.md) · [Task 00481](../tasks/00481-random-directions.md). Resume vm464 at 12k and select 600 moves per 12k block in advance with seed 48101. Give a uniform direction even if it agrees with the proposal. Train on the consequence when available, stopping supervised prefixes at injected commands and replacements. Log proposals separately from executed actions. The result becomes an immediate target four decisions after the move. Six injected timeouts gave agreement-only updates.

At 60k, 5% exploration raised correct wall forecasts from 200 to 311 of 387 for the student and 244 to 329 for the teacher. Both missed 356. With exploration off they solved 283 and 287 of 288. The new 48k decisions yielded 2,847 live clicks against 3,047 without exploration. Only 1,897 of 2,400 injections actually changed a proposal.

The Makefile takes the vm465 archive as REFERENCE and the same earlier inputs as vm465. In dev, randommoves.py schedules directions, livemaze.py applies them and longmentor.py records the interventions. randommoves_scores.py counts shared games after the handover and paired changes. randommoves_verify.py checks every supervised frame. Use longmentor_replay.py with --interventions for the GPU audit. randommoves_media.py and its HTML viewer show the proposal, the imposed move and the real outcome alongside frozen comparisons.

## vm-00467 · Simulator queries during greedy play

[Report](../00467-board-queries/README.md) · [Task 00482](../tasks/00482-board-queries.md). Resume the vm464 pair at 12k. At all 2,400 query times from vm466, replace the final command on a copy of the live history with the same random direction. Use the actual lamp texture and the board before any reset. Add 4/22 times the first forecast's board MSE on rows 16 through 63 to that update. The query path runs outside the ordinary CUDA graph. Both use one Adam step and one teacher update. The archive keeps the extra unscaled term in queries.npz and the ordinary terms in learning.npz.

The student clicked 3,059 targets after the handover versus 3,047 for greedy training and 2,847 for real exploration. The 2,400 queries included 511 wall attempts. At 60k the student solved 286 of 288 and the teacher solved 288. Correct wall forecasts rose from 200 to 267 and 244 to 289 against greedy training. Live exploration preserved more, at 311 and 329. Both models with queries missed the 356 wall threshold.

The Makefile takes the vm466 archive as RANDOM_RUN alongside the vm465 reference and earlier inputs. Under dev, boardqueries.py supplies the simulator cases. livemaze.py records the real trajectory and longmentor.py calls the ordinary or augmented update in mazementor.py. Use longmentor_replay.py with --queries for the GPU check. boardqueries_verify.py checks isolation. boardqueries_scores.py compares both references. boardqueries_media.py and its HTML template show the paired histories and test outcomes.

## vm-00468 · Doubling the simulator queries

[Report](../00468-double-queries/README.md) · [Task 00483](../tasks/00483-double-queries.md). Pass the vm467 archive as QUERY_RUN alongside the earlier inputs. In dev, boardqueries.py with --query-run preserves all 2,400 original queries and adds 600 extra draws from unused positions in each 12k block with seed 48301. The first additional query is decision 12,032. The 4/22 board loss and one update per decision are unchanged. Run play to evaluate 24k in a separate process during training. The eval target uses longmentor.py --ticks for the remaining three checkpoints. The child command needs --previous as well as --out and --vision. The corrected restart reproduced the original 24k weights and predictions.

At 60k, 10% queries raised correct wall forecasts from 267 to 306 of 387 for the student and from 289 to 298 for the teacher compared with 5%. Live exploration scored 311 and 329. At 10% the student clicked 3,051 live targets and solved 285 frozen mazes. The teacher solved all 288. Both missed the wall criterion. The existing paired_contrast.peak found the strongest cross at the correct position in 57 of the student's 70 missing cursor cases. Carryover of the old cursor can also give this result on a stationary board.

Use longmentor_replay.py --double-queries for the GPU replay. boardqueries_verify.py independently checks both groups of draws and the matched prefix. boardqueries_scores.py adds comparisons.copy for the 5% reference and reports queries.original and queries.extra on the 10% trajectory. The viewer separates the added queries from those shared with 5%. The same time and command can encounter different boards as the two students diverge.

## vm-00469 · Dream reliability through continued learning

[Report](../00469-dream-reliability/README.md) · [Task 00484](../tasks/00484-dream-reliability.md). This frozen evaluation takes BASELINE from vm454, PREVIOUS from vm464, CONTINUED from vm468 and VISION from vm451. In dev, dreamcurve.py reuses longdream.rollout on the 288 open starts for one common original and ten student and teacher snapshots. Alongside the legal walk, eight wall attempts and self-chosen actions, it tests a repeated round trip over eight legal moves and fixed uniform directions from seed 48401. Only the command strip is restored between imagined boards.

The 60k teacher succeeded on all 288 self-chosen routes with every pre-click board correct. At 32 random decisions the teacher dropped from 214 intact sequences at 12k to 132 at 60k. The student dropped from 150 to 114. The 12k teacher predicted all four boards correctly given random directions on 274 mazes and the 60k teacher on 228. Requiring a readable cursor and goal kept 274 and 230 respectively. Retained examples can overrepresent easy moves.

Use dreamcurve_scores.py for per-horizon counts, first errors, paired changes, and true and false predicted hits. dreamcurve_signals.py checks the first apparent hit per game and the coverage of readable forecasts and agreement. Count unique mazes as well as clicks. The student's 13 false hits at 60k all came from maze 281. dreamcurve_match.py compares the earlier archives and dreamcurve_verify.py independently reconstructs histories and scores. The viewer shows a 48-maze gallery from 12k and 60k with statistics for the full set.

## vm-00470 · Imagining alternatives during play

[Report](../00470-midgame-dreams/README.md) · [Task 485](../tasks/00485-midgame-dreams.md). Run `make test run OUT=/tmp/vm470-copy` in the experiment with vm451, vm464 and vm468. In dev, `midream.py` reconstructs 3,878 histories from the 60k student's open maze trials. At every eligible point try each first direction and three random movements (48501) with both frozen teachers. Restore only the command strip. `midream_scores.py` checks the cursor, goal and walls against a separate simulator replay. `midream_verify.py` rebuilds inputs and checks scores and sampled pixels. `midream_media.py` and its HTML show 96 histories, the full statistics and a video.

For 11,634 alternative paths the 12k teacher kept 11,147 with 11,100 exact. The 60k teacher kept 10,854 with 10,807 exact. Among kept paths 211 of 216 apparent arrivals were real at 12k and 214 of 220 at 60k. Requiring four readable frames discarded 80 of 292 real arrivals at 12k, including 74 correctly identified before the first unreadable board. Branches overlap. No clicks or learning here. Use the earlier teacher to test action supervision on separate training layouts.

## vm-00471 · Learning an opening move from dreams

[Report](../00471-dream-lessons/README.md) · [Task 486](../tasks/00486-dream-lessons.md). Run `make test run OUT=/tmp/vm471-copy` with vm451–453 and vm463–465. In dev, `longmentor.run(stop=24000)` keeps the vm465 maze schedule. `dreamlesson.py` continues the vm464 student and moving teacher for 12,000 decisions while a separate frozen vm464 teacher predicts four movements from each of four directions. Suffix seed 48601. Require four readable boards and no stalls, repeats or changed layout through arrival. Give the earliest qualifying first move a command-only loss of 4/22 times normalized squared pixel error summed over the five lamps and divided by 4096. The game still receives the student's greedy command. One Adam step per decision. No simulated outcomes or imagined board targets in training.

`dreamlesson_scores.py`, `dreamlesson_verify.py`, `dreamlesson_replay.py` and `dreamlesson_media.py` score, check, reproduce boundary updates and show the results. Run `python dreamlesson_distance.py --out /tmp/vm471-copy` for the distance breakdown. All 714 accepted routes really arrived. Of 49 disagreements just two offered a better move and 12 a worse one. The four-frame filter rejected seven correct direct arrivals in favor of detours. Of 223 suboptimal eligible choices 204 were farther away than four moves. On 288 open trials, both 24k students solved all. Shortest finishes rose from 242 to 248 versus vm465, stalls fell from 11 to six and total decisions rose from 4,383 to 4,398. Correct forced wall forecasts fell from 274 to 256 of 387, missing the planned criterion. One stream, repeated open layouts, no closed exam.

## vm-00472 · Distance in the visual code

[Report](../00472-code-distance/README.md) · [Task 487](../tasks/00487-code-distance.md). Run `make test run OUT=/tmp/vm472-copy` with vm451. In dev, `navprobe.py` enumerates the reachable states of 288 open mazes and compares legal successors to a goal code from the same maze. A neutral unlit frame repeated four times gives 64 × 4 × 4 codes. Euclidean distance gave 55.7% optimal choices versus 67.3% Manhattan, 39.7% versus 42.6% uniform on forced detours. Mean within-maze rank correlation was 0.099. Only legal moves are compared. All on-goal cursors vanished in decoder frames one and two, all returned in three and four. Use slot 3 zero-based for these static probes. See `navprobe_verify.py` and reusable `navprobe_media.py` plus HTML.

## vm-00473 · Action-conditioned dreams in code space

[Report](../00473-latent-dreams/README.md) · [Task 488](../tasks/00488-latent-dreams.md). Run `make test run OUT=/tmp/vm473-copy` with vm451, vm465 and vm469. In dev, `navlatent.py` fits a residual convolutional model on 1,024 layouts for 4,000 updates through four moves. It takes a neutral board code and direction. Only the predicted code continues. Decode slot 3 for inspection. `navlatent_verify.py` checks the simulation and CPU samples and `navlatent_gallery.py` shows three scripts. The predictor got 31,848 of 31,848 single moves right and kept 286 walks, 287 wall routes and 287 random routes intact through 32 steps out of 288 each. Different predictor, history and data from vm469. Supplied directions only, no clicks or policy.

## vm-00474 · Learned route cost

[Report](../00474-route-value/README.md) · [Task 489](../tasks/00489-route-value.md). Run `make test run OUT=/tmp/vm474-copy` with vm451, vm465 and vm469. In dev, `navvalue.py` predicts 0–35 moves from the frozen visual code. Train 4,000 updates of 192 positions on shortest distances from 1,024 disjoint training layouts. Take expected cost. `navvalue_verify.py` checks the data, head and scores. Open absolute error 1.11 moves including goals. Optimal choices 89.0% overall, 84.2% farther than four, 75.4% on required detours. Legal successors supplied by the simulator. No autonomous planning in this test.

## vm-00475 · Four-move planning

[Report](../00475-dream-planner/README.md) · [Task 490](../tasks/00490-dream-planner.md). Run `make test run OUT=/tmp/vm475-copy` with vm451, vm473 and vm474. In dev, `navplan.py` scores all UDLR branches to depth one or four with the frozen action model and cost head. An over-50% probability of zero distance gets priority by earliest depth. Otherwise minimize expected final cost. Act on the first command and replan, with Click supplied on visible overlap. `navplan_verify.py` checks branches, commands and counts, `navplan_gallery.py` shows routes. Use IEEE float32, since TF32 exceeded a sample CPU tolerance. Four-step search gained 17 solves but reached only 83 of 288. Distant optimal choices improved from 3,524 to 3,726 of 4,465, while near choices worsened. All 205 four-step timeouts repeated a state.

## vm-00476 · Moving target projection

[Report](../00476-moving-target/README.md) · [Task 491](../tasks/00491-moving-target.md). Run `make test run OUT=/tmp/vm476-copy` with vm451, vm465 and vm469. In dev, `navjoint.py` learns the last visual projection at 0.00001 during vm473 dynamics training. Targets follow with EMA 0.005. Freeze the live projection, refit vm474 costs and run vm475 planning. `navjoint_verify.py` checks all EMA steps and both forecast and action results. Intact dreams stayed at 860 of 864 over 32 steps. Four-step solves increased from 83 to 93 with 46 gains and 36 losses. Of 195 timeouts 139 involved a blocked move. One run, static boards, privileged cost labels and automatic clicks. This comparison bundles encoder adaptation with EMA.

## vm-00477 · Original and reversed controls

[Report](../00477-control-switch/README.md) · [Plan](../tasks/00492-control-switch.md) · [Reproduce](../00477-control-switch/Makefile)

Run `make -C 00477-control-switch test run OUT=/tmp/vm477-copy` from the topic with vm451, vm465, vm469 and vm476. Start from the vm476 projection, movement predictor and route estimator. Two lit lamps indicate reversed horizontal controls. Compare adapting just the movement predictor with also updating the final projection and EMA target. Then cross each branch with unchanged or separately adapted distance estimates.

One B-only stream erased A on all 14,032 commands where the correct result differs. Both branches learned 14,031 B outcomes. On 14,016 A trials the model produced the B answer instead. All 7,962 boards reconstructed correctly and vertical accuracy on A remained over 99.9%. Fixed vision could not preserve the original mapping in the shared movement model. These are open probes, one switch and one seed.

## vm-00478 · A small adapter in front of the movement model

[Report](../00478-command-adapter/README.md) · [Plan](../tasks/00493-command-adapter.md) · [Reproduce](../00478-command-adapter/Makefile)

Run `make -C 00478-command-adapter test run OUT=/tmp/vm478-copy` with vm451, vm465, vm469, vm476 and vm477. The adapter adds a linear function of five raw lamp intensities to a 4 × 4 identity. Training uses continuous rows and four latent steps. Planning takes the largest entry in each row and remaps only the predictor input. Keep projections in batches of 192 during optimization to match the vm477 initial objective. Caching all projected codes together changed GPU rounding enough to trip the first-loss comparison.

With the same 2,000 B-only updates as vm477 the adapter kept every original prediction and reached 14,015/14,032 correct in both modes. The B mapping settled by update 335. A never switched. The learned horizontal score differences weight all lamp positions almost equally, so total brightness explains this result. One switch and one seed. A solves stayed at 93. B reached 34 with the original cost head versus 54 after training the full predictor.

## vm-00479 · Equally bright control patterns

[Report](../00479-equal-lamps/README.md) · [Plan](../tasks/00494-equal-lamps.md) · [Reproduce](../00479-equal-lamps/Makefile)

Run `make -C 00479-equal-lamps test run OUT=/tmp/vm479-copy` with vm451, vm465, vm469, vm476 and vm478. Mode A now lights Up and Down. B keeps Left and Right lit. A separate direction input supplies the attempted button. The reference process checks the frozen model and planner under the correct mappings before a fresh process repeats vm478's unchanged B-only training stream. All 2,000 losses and all adapter weights matched exactly.

Both patterns switched together at updates 329 and 335. The adapter reached zero paired correct forecasts on 14,032 conflicts versus 14,005 when supplied the correct command mapping. This supports the brightness explanation of vm478. The new A lamps by themselves lowered reference solves from 93 to 45. The learned mapping lost the other 45. B still solved 34 of 288. This tests transfer to a previously unseen cue after training with B alone.

## vm-00480 · Centering the five lamp readings

[Report](../00480-centered-lamps/README.md) · [Plan](../tasks/00495-centered-lamps.md) · [Reproduce](../00480-centered-lamps/Makefile)

Run `make -C 00480-centered-lamps test run OUT=/tmp/vm480-copy` with vm451, vm465, vm469, vm476 and vm479 available. Subtract the mean across all five lamp inputs to the adapter separately on each board. Keep the frozen vision input and all other settings the same as vm479. Reference forecasts and routes matched byte for byte.

With one seed and 2,000 B-only updates the centered adapter kept the A command mapping and learned B by update 486. It reached 14,005/14,032 paired correct forecasts and recovered all 45 original solves while keeping 34 in B. The two patterns use disjoint bright pairs. The score change from identity on A was minus two thirds of the change on B up to rounding, protecting the default rule. Retention of a learned rule while learning a second one remains open.

## vm-00481 · Two learned reversals

[Report](../00481-second-rule/README.md) · [Plan](../tasks/00496-second-rule.md) · [Reproduce](../00481-second-rule/Makefile)

Run `make -C 00481-second-rule test run OUT=/tmp/vm481-copy` with vm451, vm465, vm469, vm476 and vm480 available. The 80 weights from vm480 start a new AdamW schedule. A now reverses Up and Down, B still reverses Left and Right. Only A supplies gradients. The simulator uses the real controls for every checkpoint, so the initial A scores must be recomputed. The conflict set now contains 14,086 vertical and 14,032 horizontal cases.

Both mappings worked from update 338 through 2,000. Joint movement accuracy was 28,082/28,118, matching the correct-mapping reference. B never switched directions, although its Left and Right margins shrank from 0.893 and 0.895 to 0.197 and 0.180. After accounting for optimizer weight decay, A updates shifted the scores in B in the opposite direction at two thirds the size. One seed, one switch, disjoint lamp pairs and different reversal axes. The planner gained 45 A solves and retained all 34 in B.

## Research idea · Let the fast model dream and the slow model learn from experience

Proposed, untested. Can a fast model explore imagined futures, even at the cost of temporarily learning false predictions, while the slow model stays grounded in actual experience?

1. **Start from the slow model.** It can encode the current observation and recent history into a starting state for the fast model. An open question is whether it can also generate plausible, diverse starting states for past situations without storing an experience log.
2. **Dream inside the fast model.** Let it propose actions, imagine consequences and update its own weights. Keep all dream updates local. If its predictions drift, test whether decay or a reset from the slow model restores useful behavior.
3. **Ask the slow model to critique the proposals.** A value estimate trained on actual rewards could judge whether the candidate actions improve the chance of reaching the goal. An action can be unfamiliar and still be useful. Track predicted success separately from whether the imagined transitions look physically plausible.
4. **Learn through execution.** Choose a path, execute its next action in the live world and observe what happens. The chosen path influences the slow model through the actions actually taken, their observed consequences and rewards. Reconsider the remaining steps after each observation. Keep unexecuted branches and fast weight changes out of slow training, including indirect transfer through a moving average.

For the cursor game, a fast model might imagine passing through the obstacle. A real collision should teach the slow model that the cursor stayed put. Compare predicted and realized success on chosen paths, then test the slow model alone with dreaming disabled to see what it retained. The [simulator-checked dream proposal](../00434-soft-ramp/README.md#proposed-follow-up--simulator-checked-dreams) offers a separate way to measure errors in imagined transitions.

## vm-00486 · Require arrival and immediate departure

[Report](../00486-cursor-memory/README.md). The earlier paired vision
check still passes. In histories with a reversal immediately upon arrival,
all 572 overlapping pairs per alignment failed through the full record.
The other 580 legal moves, 1,152 wall pushes and 13,824 misses passed.
Keep simulator labels and compare before compressing. The CPU preflight
in `cursor_memory.py` and `cursor_memory_verify.py` replays both event
orders on 288 mazes. `inspect_cursor_memory.py` reads the archived arrays.

## vm-00487 · Separate slots from bytes

[Report](../00487-cursor-patches/README.md). Read V486 source arrays with
`cursor_patches.py`. The first retained image and a patch change map per
later stored frame allow exact transport. The full unpadded sequence cost
10,832–11,056 bytes. With six four-frame slots, share the four exceptions
instead of splitting them equally by time. Both methods kept every spread
maze. Only sharing handled crowded shifts. Check lights unrelated to the
events before assuming pixel deviation identifies important changes.

## vm-00488 · Challenge the time scale of the selector

[Report](../00488-cursor-flash/README.md). Use the median of three
consecutive frames only for ranking. Store original patches. All
288 histories survived isolated flashes and none survived two-frame
flashes with this ranking. Full histories still only cost up to
12,592 bytes under the 24,592-byte reserve. Check same-duration
distractions and genuine brief events before adopting this filter.

## vm-00489 · Read the detail after choosing a question

[Report](../00489-cursor-index/README.md). Index identical 4 × 4
patches in each clip and store only changes in their IDs. Paired
flashes and commands survived with every pixel correct at 3,845.5
bytes per history. Unindexed storage was 70.7 bytes smaller.
Index reduced average random point reads from 39.3 to 26.8 bytes
against Full, largely from avoiding its long tail. Most tied.
Generalization to noisy observations remains open.
