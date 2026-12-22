# Task 00325 · Learn a new rule on the uninterrupted stream

Both new policies in [task 00324](00324-entry.md) passed the three regular starts. Test actual learning from the original vm-00241 predictor. It knows A and Discs and has no trained D view. Does discovery of a writer on a changing stream preserve those skills while adding D?

## Same data and same model

Use the A-first order of the new 48k sequence in task 00324, with no interruption added. Use the exact **One**, **Wait24** and **Provisional** assignments verified there. One is the immediate-admission control that failed at routing motion. The other two passed. No supplied boundaries within the stream. The fixed visual encoder and the original frozen probe can be run before training because those choices depend only on completed observations. The original predictor shares its fixed parameters with the learner. The input audit uses a separate frozen execution of that predictor.

Start each run from the same single working Transformer with three small private contexts, 15,808 values and two moments each, initialized from vm-00241 at 960k including clocks. Keep frozen vision, AdamW at 0.00030 and all other settings of [task 00310](00310-packed.md). Apply one update for every completed training window from tick 38 through 48,000, including transitions. Provisional writes immediately to the designated spare even before its routing key becomes permanent. All these neural updates survive. No replay, abstention, specialist initialization, oracle or task labels.

## Test the integrated mechanism

Evaluate the usual open histories at 0, 500, 3k, 6k, 12k, 24k, 36k and 48k ticks. Use the closest committed center on the 24 visible frames as the primary selector, requiring one predictor per history. If there is no center use slot zero. The test can only see routing statistics accumulated up to its tick. Measure the suffix selector across all views and each view separately as diagnostics. Testing cannot change training or routing. Use the same A/D conflict joint accuracy at +7, individual letters, and food and poison on Discs at +8.

Require 60% joint, 80% D and 45% food at 24k, 36k and 48k for a successful pilot. Report the earliest sustained pass, every failure and the cost to A and motion before D is learned. Report any case where a control failing to assign motion still preserves the skill or a successful assignment fails to preserve it. Use all scores, including negatives. This is one known sequence. The other two starts and the pulse have not been trained here. Do not choose between successful candidates on tiny differences in score.

Check frozen shared parameters, all inputs and assignments, clocks and idle state, common prefixes and every readout. Recount scores and independently replay training through tick 1,000, including both the first recruitment and confirmation, from the original optimizer state. Require the final test keys to match task 00324 exactly. Stop for integrity failures or invalid values. Keep the closed exam sealed.
