# Which cursor experiments should we repeat with new vision?

**Recommendation, 2026-12-25.** Start with two fresh six-block Transformers, one per frozen encoder and decoder, and the same demonstrations. Use the saved checkpoints to ask three questions. Can they play with real feedback? Can they predict the next board? Does that prediction hold up when fed back? This is enough to decide whether to revisit the expensive studies.

This inventory covers **20 cursor-only studies, vm-00417 through vm-00436**, on the six-by-six game with a cursor, ring and five command squares. All used the same frozen [vm-00222 vision](../00222-duration/README.md). A study counts here if its own training and tests use the cursor game exclusively. Some started from pretrained weights. The ten mixed-world studies vm-00407–00416, including their follow-up probes, are excluded from the repeat plan. These are recommendations, with all game scores taken from the original reports.

| Priority | Studies | What we would do |
|---|---|---|
| First | vm423, vm431, vm433, vm436 | Use the visible-obstacle demonstrations for one old/new training comparison. Score detours and imagined boards on the checkpoints. |
| Next | vm419–420, vm432 | Test learning from the student's own commands and the moving teacher. Extend training only when needed. |
| Conditional | vm417–418, vm422, vm429–430 | Revisit size, obstacle novelty or adding a teacher at play if the first tests warrant it. |
| Defer | vm421, vm424–428, vm434–435 | Keep the historical results for familiarity, rewards, sampling and growth. |

## The shortest useful sequence

1. **Teach the same game twice.** Start with the no-teacher condition of vm431, using identical random W192 weights (seed 23301), fresh Adam state, the same 100k vm423 demonstrations with one off-route obstacle, and the original learning rate of 0.00003. The demonstrator's route never requires a detour. Compare old shared vision with the new frozen pair on the same hardware. Save the learning curve and keep the 100k demonstration checkpoint. If either is still learning, use vm432's continuation to 500k demonstrations before drawing conclusions about capacity. Also compare at matched real-game skill.
2. **Measure imagination immediately.** Run vm436's diagnostic on both sets of checkpoints, with real observations as a control. First check vision alone on the true frames. Next compare predictions against the simulator executing the predicted command. Finally feed predicted latent codes back for up to 12 decisions. Report commands, cursor, target, obstacles and uninterrupted whole-board accuracy separately. Only call a layout familiar if the checkpoint has seen it. Use vm433's obstacle positions and horizontal/vertical breakdown on the same checkpoints. Neither diagnostic needs extra policy training. A six-block model adapts vm436's test. The original used the twelve-block vm435 student.
3. **Test what survives self-play.** Once acquisition is comparable, train a fresh Ramp student for each vision model, starting from the same random weights on demonstration one. Ramp gradually increases the penalty for disagreeing with a moving average of the student. Continue each student into real-board play with learning. Compare against the corresponding no-teacher student and a frozen evaluation, before and after play. Separate losses on previously solved starts from newly acquired wins. Start with 100k decisions, leaving the long vm432 confirmation for a result worth following. The 500k practice branch starts from demonstration weights before play.

Keep the original 24 input frames and eight outputs for this comparison. Those outputs show **one** decision, four command frames then four board frames. Test four different future moves separately. Preserve the original four-frame mean for comparison, and also score individual frames. Keep the same open starts and hardware. Re-encode raw histories and targets. The latent tensor has the same shape in the recent vision studies but its meaning can change, so swapping vision around an old trained predictor could measure a mismatch. Rebuild any moving teacher from its matching student. Self-play will diverge once actions differ, even under identical random seeds.

If vision alone improves while whole-board prediction still fails, investigate the predictor and temporal training targets before repeating the other sweeps. If the gap grows only after feeding predictions back, investigate rollout training. Keep archived results as historical reference. In vm429 even repeating the same no-teacher branch on another GPU changed final obstacle wins from 114 to 53.

## Study by study

The numbers link to the original reports. **Repeat** calls for training, **score** uses new saved checkpoints, **include** folds a check into another study, and **defer** leaves it until a specific question returns. The standard measures are first or both targets on 180 empty starts and one target on 360 obstacle starts. Frozen tests turn off learning and exploration.

### Size, self-play and obstacles

| Study | What happened with shared vision | Recommendation |
|---|---|---|
| [vm417](../00417-cursor-width/README.md) Width from scratch | After 100k empty-board demonstrations W192 clicked 138 first targets, W96 clicked 33 and W48 clicked zero. | **Repeat selectively** if testing sample efficiency or size. Start with W192 and W96 on the same stream, separate from the obstacle baseline. |
| [vm418](../00418-cursor-million/README.md) Another million demonstrations | W24 went from zero at 100k to 177 first clicks at 1.1M. W48 and W96 ended perfect on both targets. | **Include** longer checkpoints for promising widths. Defer the full six-model million. |
| [vm419](../00419-self-play/README.md) Learning from own moves | Raw predicted squares lost every first click by update 32. Redrawn commands kept all 180 pairs at 50k and zero pairs at 75k. | **Repeat** from a competent empty-board checkpoint. Include early measurements at 1–32 updates and continue the redrawn condition past 50k. Only Raw copies predicted command pixels. In both conditions the simulator supplies the board. |
| [vm420](../00420-cursor-loops/README.md) Repetition loops | Slower and frozen weights preserved both clicks through the vulnerable segment. An escape rule increased movement without reliably hitting targets. | **Include** frozen and 10× slower controls with vm419. Track repeated commands, motion and hits separately. |
| [vm421](../00421-cursor-familiarity/README.md) Familiarity | Both slower runs ended at 180 pairs. The familiarity rule never changed a move during live training. | **Defer** a separate run. Count how often the rule actually changes moves during obstacle play. |
| [vm422](../00422-cursor-obstacles/README.md) Obstacles only at play | With exploration removed after 100k, the explorer solved 1/360 obstacle games. | **Repeat alongside vm423** if testing visual novelty, using a matched student trained on empty boards. |
| [vm423](../00423-visible-practice/README.md) Obstacles during demonstrations | A visible off-route block raised first clicks on 180 clear routes from 21 to 179 before play. The explorer later solved 114/360 unassisted. | **Repeat the demonstration condition first** in vm431. Add vm422 for the matched comparison. A board-trained encoder has already seen blocks even when the student has not. |
| [vm424](../00424-click-boost/README.md) Click boost | Temporarily increasing the learning rate cut live success from 65.6% to 35.0%. | **Defer.** The new vision alone gives little reason to retry this rule. |
| [vm425](../00425-eligibility/README.md) Eligibility trace | Crediting recent moves raised obstacle wins from 114 to 123. More empty-board skill survived. | **Defer** until we have a stable self-play baseline and need to test credit assignment. |
| [vm426](../00426-temperature/README.md) Adaptive sampling | Early gains faded. Final obstacle wins were 119 versus 123 for Trace. | **Defer.** Check command margins with the new decoder before selecting a temperature. |
| [vm427](../00427-on-repeat/README.md) Sampling on repeats | Empty-board wins fell from 153 at 75k to 67 at 100k. | **Defer** unless the new model also gets trapped on repeated boards. |
| [vm428](../00428-click-dip/README.md) Click dip | Halving the learning rate around clicks cut live success to 27.8%. | **Defer** for the same reason as vm424. |

### Teachers, transfer and imagination

| Study | What happened with shared vision | Recommendation |
|---|---|---|
| [vm429](../00429-teachers/README.md) Moving teachers | After 100k decisions Reward kept 180 pairs and solved 195 obstacle games. The matched control kept 14 and solved 53. | **Repeat the core comparison** if isolating the effect of adding a teacher only at play. Branch from a shared, competent demonstration checkpoint. |
| [vm430](../00430-mean-penalty/README.md) Constant teacher penalty | Mean kept 180 pairs and solved 188 obstacle games, close to Reward's 195. | **Include** Mean as the simple first teacher for vm429. Defer reward timing. |
| [vm431](../00431-cold-teachers/README.md) Teachers from scratch | Ramp solved 94 pairs versus Control’s 137 after 100k demonstrations, then 86 versus 5 after 100k play. | **Repeat first.** Start with Control for both vision models. Then add Ramp to distinguish acquisition from retention. |
| [vm432](../00432-long-teachers/README.md) Long teacher training | All four reached 180 pairs after 500k demonstrations. After 500k play Ramp kept 176 versus Control's 3. Mean led obstacles with 166/360. | **Repeat selectively** from the pre-play branch. Use Ramp and Control, adding Mean if obstacle transfer is the priority. |
| [vm433](../00433-detour-context/README.md) Context and geometry | Moving one obstacle one cell changed Ramp's success from 1/192 to 152/192 on vertical trials. | **Score early.** Test both directions, obstacle position and recent history. Keep the same cursor and ring for paired comparisons. |
| [vm434](../00434-soft-ramp/README.md) Mild temperature | After further play Mild won 2/72 vertical detours versus Greedy's 1/72. | **Defer.** Check frozen action changes first if vertical failures persist. |
| [vm435](../00435-grown-practice/README.md) Twelve-block practice | After another 500k demonstrations the doubled model kept all 180 pairs but solved no forced detours. Demonstrations taught none. | **Defer.** For a growth test include a six-block continuation with the same extra practice. |
| [vm436](../00436-dream-horizon/README.md) Prediction horizon | Vision alone scored 0/996 with sharp templates and 987/996 with calibrated ones. Calibrated forecasts got 609/996 whole boards at step one and none by step three. | **Score first**, including vision-only readout calibration, simulator feedback and free rollouts. A sharper reader can improve the metric even when dynamics are unchanged. |

## Keep the vision checks as a separate suite

[vm437](../00437-board-vision/README.md) includes the old shared model as a reference alongside the board-specific clean and denoising models. [vm438](../00438-vision-loop/README.md) checks drift over 1,000 reconstructions. [vm439](../00439-many-obstacles/README.md) adds zero to ten obstacles and variable noise. [vm440](../00440-command-texture/README.md) separates speckled, uniform and dark commands. [vm441](../00441-flat-feedback/README.md) averages the command squares at every pass. [vm442](../00442-two-pass-vision/README.md) trains through a second reconstruction.

Reuse clean and noisy one-pass tests, all command states, object counts, and uninterrupted accuracy on the same layouts for future candidates. Keep manual smoothing as a reference. A static reconstruction can stay perfect forever by copying the board. A world model must move the cursor correctly while preserving everything else.
