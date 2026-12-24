# Task 00435 · When predicting the wall is easy

Can the cursor avoid a loop without any teacher signal? Reconstruct the Lit run of vm-00419 at 50,000 decisions and continue through decision 56,000, enclosing its first departure from the demonstration policy at 54,274. Use the original 4090, game stream, episode and lighting seeds, 24-frame history, 8-frame forecast, 6 × 6 board, frozen vision, Adam state and learning rate 0.00003. The real game renders the executed command with noisy lights and supplies the actual board. Never train on a teacher move, reward, test, or replay. Teacher agreement is descriptive. A policy can legitimately predict a stationary world.

## Comparisons

- Normal must reproduce the original pre-action square predictions, actions, board transitions, resets and losses exactly for all 6,000 decisions. Stop if this fails.
- From the same 50k fork, compare Frozen (no more updates), Slow (0.000003) and Mask (omit only the 1,280 command pixels in the first four frames from direct squared pixel loss, keeping the full denominator and latent loss).
- Hold freezes immediately before update 54,274. Skip omits only that update including moments and clocks. These two timing probes use hindsight. They do not tell the model which move was preferable.
- Try inhibits each action already executed on the current visible board during this episode and selects the highest remaining prediction. Clear the board's list on exhausting all five. Rest skips the whole optimizer update whenever the resulting board has appeared in this episode, including a stationary outcome. Both combines them. Use exact board pixels with the command strip off as keys. These rules know no locations, walls, goals or future outcomes when selecting actions.
- For a direct rescue test use the failed 100k Lit weights frozen on the same 50k game stream and history, with and without inhibition (Escape and Stuck). These two runs measure deployed behavior with a fixed predictor.

Preserve the original tie rule unless inhibition needs an alternative. Reset short memory at episode boundaries. Keep teaching signal, decision rule and optimizer gate distinct. Score the blocked proposal and the actual command separately. Runs that diverge can reach different episodes in the same budget.

## Measures and checks

Measure live behavior over the full interval and especially the common final 1,000 decisions (55,001–56,000). Count unchanged boards, visits to new boards within episodes, instantaneous reversals and repeated board-action pairs. Measure target completion, command diversity and agreement with the horizontal-first policy. Compare prediction error for the actual resulting board, separately from action and latent errors, including both moving and stationary outcomes. Check whether motion improves at least 20 percentage points versus the matched baseline while target completion remains low. A successful behavioral recovery needs at least 80% of resolved targets in the final 1,000 and retained first clicks on at least 144/180 fixed starts without assistance. Report both tests separately.

Test frozen predictions without intervention using vm-00419 Standard on the open starts at 50k and densely around the change in Normal, and at the end of each continuation. Check first and both targets and all-move agreement. Check whether a single update changes general behavior or whether repeated updates are needed. Distinguish a change to the action rule from learning and from broader retention. Record incidental overlaps with reserved starts. No closed exam. One sequence, chosen around a known failure, so a short survival does not establish long-run stability.

Verify the real trajectories independently, check the initial condition and optimizer behavior, and reproduce results from a clean tag. Publish model code, tests, video and a comparison viewer.
