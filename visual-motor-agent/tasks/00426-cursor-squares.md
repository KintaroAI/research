# Task 00426 · Do five command squares preserve cursor control?

Repeat the acquisition, switch, return and update comparisons of vm-00407 through vm-00410 as one matched experiment. Use a continuous Ordinary run both for the Mixed condition and for both practice curves. Branch Fresh at its 100k weights and Adam state. Reuse the letter results for the direct comparison. One sequence per method, no training replay, no world IDs, no teacher during testing and no closed exam.

## The change

Use the approved preview. Keep the 64 × 64 world and change the command strip. In U, D, L, R, C order place five 8 × 8 squares at row 4, columns 8, 18, 28, 38 and 48, counting from zero. Off is 48. A demonstration lights exactly 48 randomly selected pixels to 225 in just the commanded square, independently in each of four frames showing the old board. Four outcome frames follow with all squares off. Use seed 42601 across 100k teaching then 12k return decisions, paired across methods. Score the forecast by summing each square across its 64 pixels and the first four frames. Highest sum wins, an exact tie spends one action with no move. No confidence cutoff. Feed back the actual command rendered with the same rule (seed 42602 indexed by trial and decision) and the true result. Never feed a predicted board or teacher correction.

Check exact inputs and the vm-00222 frozen codec before training over all 1,296 boards and every command. Require exact actions and at least 95% recovery per command through vision. Test exact off ties. Also report winners on reconstructed unlit squares and board localization. A relative maximum will force a vote even for tiny reconstruction noise. Off frames are never decision targets, so use their reconstructed votes as a diagnostic only.

## Comparisons

Start from the vm-00241 P1 Transformer, fixed vm-00222 vision and fresh Adam. Use identical demonstrations (seeds 42202 and 42203), trials (42201) and the same vm-00402 motion sequence. Teach for 100k decisions, then 100k frames of Discs, 100k frames of Breakout and 12k new cursor decisions. One update per decision or motion frame. Keep the existing latent and pixel losses, architecture, 24-frame history and eight-frame forecast. The first 31 Discs windows cross the switch. Reset history at new two-target demonstrations. Preserve optimizer state across phases.

- Ordinary uses all weights at 0.00003. Lower LR updates all at 0.00000921758757463284. Random 10% and Random 30% select 269,920 and 809,760 weights afresh per step using paired seed 41801 and 0.00003. Pause moments and clocks outside the selection. All weights predict in every method. Match vm-00410 hardware, Lower LR and frozen tests on the 3090, the rest on the 4090.
- Use the same 27 checks as vm-00410. Test at initial practice 0, 32, 100, 500, 2k, 6k, 12k, 24k, 48k, 75k and 100k, after 1, 2, 4, 8, 16, 32, 500, 10k, 100k and 200k updates away and after 32, 100, 500, 2k, 6k and 12k return demonstrations.
- Fresh discards the 31 trailing frames at the Discs switch. Use only complete Discs windows and compare after 0, 1, 2, 4, 8, 16, 32 and 500 updates. Compare also after 32 incoming frames (Fresh 1 and Ordinary 32). Report the first sampled fall below 80%. If both fall by 32 updates then mixed history was unnecessary for such an early failure.

## Decisions

Test frozen weights on 180 withheld starts, 180 matched familiar starts and 36 click-ready boards. First click within 12 decisions on withheld starts is primary. Count reaching, shortest hits, both hits with 12 more decisions, optimality, initial command direction, ties and the mean difference between the top two squares. Report decisions below one gray level of separation. Compare against the exact same tests in the letter study. Report repeated commands and failures on aligned clicks where useful. A forced action can hit by accident.

Acquisition at 100k requires 80% and a gain of at least 30 percentage points over P1. Retention after 200k away requires acquisition, 80% and at most ten points lost. Count recovery only after acquisition, at the first check within five points of the taught score. Compare the first observed 80% and 95% on return with initial practice. Check open +8 motion centers within two pixels at 0, 100k, 200k, 300k and 312k, and report A at +7 separately. Require ball accuracy at 300k ten points above both copying and the 200k model, as well as cursor retention, for joint success. Report weight displacement and coverage. A single data order and the simultaneous change of rendering and reader limit causal conclusions.

Verify streams, held-out exclusions, masks, optimizer, forecasts, command pixels, simulator histories and motion with independent code. Archive outputs, viewer and video. Review, commit, tag, verify and push.
