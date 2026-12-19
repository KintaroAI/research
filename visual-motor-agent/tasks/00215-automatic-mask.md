# Task 00215 · Can forecast error choose a mask when the world changes?

**Approved for vm-00200 · 2026-12-19.** Test the two [vm-00199](../00199-routed-mask/README.md) paths at 240k ticks, both training seeds, frozen. Training used the true world. This pilot hides the world and switch times from the inference rule. No updates or new lives.

## Hidden switches

Use the four open recordings (1001, 3001–3003), with 16 copies each. Leave 2001 closed. Take 125 consecutive frames per world around each regular start s, from s−63 through s+61. Interleave these chunks in order, Breakout first on even copies and Discs first on odd copies. Each world pauses during the other one's visits. This gives 64 streams of 4,000 frames with 31 switches apiece per seed. Keep history through every switch.

After each observation from the 32nd onward let both paths forecast the last eight observed frames from the preceding 24. Choose the smaller sum of squared pixel errors, ties to A (Breakout). B is Discs. No access to time, other inputs, true labels or future frames. Save choices before scoring. For each forecast, use the chosen path on the most recent 24 actual frames and hold it for the entire rollout.

## Decisions set before scoring

1. **Settled accuracy.** Require at least 99% correct on observations 32 through 125 of switched visits, separately in each direction for each training seed, pooling the four recordings.
2. **Switch delay.** Require at least 95% of switches in each direction for each seed to begin a run of eight consecutive correct choices by observation 16. Count from one, including the first new observation. Report median and 95th percentile, failures and first correct choice. An eight-choice run can only be confirmed seven ticks after it starts.
3. **Forecast cost of hiding the label.** At the regular starts (observation 64, including first visits) require +16 ball and food accuracy within two pixels to fall by no more than three percentage points versus the true mask for each seed and recording. Count missing objects as failures. Check the true-mask scores against vm-00199 at 240k. All three requirements must hold for a pass.

Report all valid ticks and both directions. Separate startup from switches. Also forecast after 1, 4, 8, 16, 24 and 32 new observations on switched visits only. Compare both masks, the selected mask and the true mask on identical history. Check +8 and +32, missing objects, food centre and area. Distinguish wrong choices from poor forecasts due to mixed history. Time one +16 prediction with and without automatic selection on the same GPU, including both eight-frame forecasts for selection. Show examples from seed 1, recording 1001, in both directions.

A single final checkpoint per seed, fixed visit length, two visually distinct familiar worlds and one weight partition limit this look. The two seeds see the same streams. Do not infer performance on unfamiliar worlds or use the selector for training in this experiment.
