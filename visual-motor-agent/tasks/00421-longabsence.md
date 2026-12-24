# Task 00421 · How much survives 200,000 ticks without practice?

Test four single Transformers, one life each, on exactly the same 400,000 frames. Use P1 (vm-00241 Run 972k), fresh per-coordinate Adam and vm-00222 frozen vision. Keep the full predictor in both forward and backward passes. From tick 32 take one step per tick on the latest 24 observed and eight target frames. Keep windows that straddle switches. No replay, world labels, resets or retuning. Use the open evaluation only. Keep the closed exam sealed.

* Ordinary updates all 2,699,200 weights at 0.00003. Slow updates all at the fixed vm-00404 rate of 0.00000921758757463284. Train both on the 4090.
* Random 10% and Random 30% use seed 41801 on the 3090 and rate 0.00003. Select 269,920 or 809,760 positions from fresh random scores at each tick. Pause unselected weights, moments and clocks. Use the same random draws at the two budgets. Evaluate all four on the 4090.

Rearrange the authenticated vm-00402 stream in memory, keeping the original 2,000-frame clips in order within each world. Use A visits 1–50, Discs 1–50, Breakout 1–50 and A 51–100. Thus the active world changes only at 100k, 200k and 300k, with different letter boards on return. The first frame of a new world arrives one tick after each of those checks. The new history differs from the short alternation experiments in both order and exposure counts. Compare these four methods directly.

## Readings fixed in advance

Check all skills at the start and after 500, 2k, 10k, 25k, 50k, 75k and 100k in the initial A block. In each later block add checks at 32, 100, 1k and 4k. Count correct A positions at +7 and object centers within two pixels at +8. Include all seven letter timings and missing balls.

* Primary measure is A at tick 300k before any return training, and its drop from 100k. Also report the 200k value, worst recorded point while away, and the first sampled drop of 10 and 30 points. Call A retained if it scored at least 80% after practice and before returning, losing no more than ten points. Flag a fall of 30 points or more as severe interference. A low score can recover, so assess persistence separately. If performance returns to within five points of the 100k score, report whether that happened before returning or how many observed return ticks it took. Show the final 400k scores separately.
* Compare Discs food and poison at 200k, 300k and 400k. For each, report whether the decline is at most five points after 200k away. Compare ball and paddle at 300k and 400k. Count ball acquisition at the end of Breakout if it beats both copying and its own 200k score by at least ten points. Do not credit a low, flat score as successful retention.
* Trace the early switch effects, including identical questions 500 ticks after each switch. Track parameter displacement per phase and selection coverage. A single stream gives a comparison on this sequence. With no 200k absence for Breakout, the ball result has a shorter horizon. Recovery alone cannot distinguish remaining knowledge from fast relearning.

Check input and source hashes, optimizer isolation, update counts, masks, clocks, and reconstruct both selections and sampled optimizer steps. Regenerate new forecasts twice, independently recount every saved score and get independent readings. Archive the chart, video, viewer, logs and weights. Document, commit, tag, verify and push.
