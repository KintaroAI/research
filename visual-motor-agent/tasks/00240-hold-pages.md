# Task 00240 · Hold a page for seven ticks

Repeat the [whole-page text run](00239-text-rate.md) with just one change in the world. Each page of 16 consecutive characters stays on screen for seven ticks total. Will repeating the page improve reconstruction through the existing visual system? Does a single Transformer become better at predicting a page it has never seen?

## One new run

- Freeze the existing 80k visual weights of vm-00222. Use the same fresh seed 1 predictor draw as vm-00224 Page, fresh AdamW, learning rate 0.00003, no weight decay or replay. Use only the same 64 × 64 printed Shakespeare world. No new training conditions or tuning.
- Begin at training character 200,000. Page k covers characters 16k through 16k+15 relative to this offset. At zero-based tick t show page floor(t/7). Reset observation history every 500 ticks while the text clock continues uninterrupted. The final display is cut off by the 48,000 tick limit. Train on every complete 32-frame window in an episode. Use the first 24 frames to predict eight jointly, optimizing squared latent and pixel errors. Save at 0, 3k, 12k, 24k and 48k. Verify updates, clocks, inputs, weights and frozen vision.
- The one-tick reference is the archived vm-00224 Page run. The number of updates is matched. The amount of text, amount of repetition and distinct pages of context differ. This is a one-seed pilot.

## Test without credit for copying

Keep the 512 registered Page continuations from open recordings 1001 and 3001–3003. The closed set stays untouched. For each passage construct all seven possible ages p of the final observed page (0 through 6). The next page starts at +7−p and is always present at +7. The same 24-frame history length covers four or five distinct pages. Predict eight frames once per history. No subsequent frames enter the predictor.

1. Primary test at 48k. Read all 16 cells at +7 against the original Page +1 on exactly the same characters. Average all seven ages equally. A win needs a two percentage point gain and a higher clear-correct rate. Require a two-point margin over both last-frame copy and the training frequency baseline for useful prediction. Include the propagated bigram, non-whitespace accuracy, blanks, common guesses, whole-page hits and paired changes. Use the first eight characters as a secondary comparison.
2. Show first appearance at +7−p and +7 for each age. Contrast ordinary +1 scores with copying. Only age 6 sees a new page at +1. The seven views of each target are dependent. Repeated positions within a display do not count as additional new text.
3. Separately encode and decode the true future clips for both formats. Compare letter fidelity at +7 and onset. Keep the earlier 95% threshold for adequate visual fidelity. Report gains separately from prediction. Check the source archives, score independently from pixels, and provide a video and standalone comparison.
