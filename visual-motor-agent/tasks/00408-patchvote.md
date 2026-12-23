# Task 00408 · Can different predictors supply different regions of the same forecast?

Follow up [vm-00391](../00391-tencontest/README.md) without training. Use all ten saved Transformers at each of the last six checks (850k through 1M, 30k apart), frozen vm-00222 vision and exactly the same open 24-frame histories. Keep the closed exam sealed. This is a controlled selection test across the ten models available at a checkpoint. The pair is chosen afresh per question. It does not recreate the online pair or require access to the upcoming world label.

## Selection

Every model forecasts frames 17–24 using only the first 16. Compute observed pixel squared errors over those eight frames. Retain mean error for the whole image and a spatial map of mean errors for 8×8 nonoverlapping pixel patches. No future truth, model training, world identity or label-informed choices. Take the two lowest global errors in stable ID order. All candidates forecast the same next eight frames from all 24 observations. Apply the same map throughout that block.

* **Whole** uses the global winner alone. Verify its scores and usage against the original Auto diagnostic and the component predictions against the saved open archives.
* **Mean** averages the two unrounded predicted images. **Global** blends the same two with inverse whole-image error weights.
* **Hard** chooses the better of the two independently on each 8×8 patch. **Soft** blends by inverse local error. Use epsilon 1e-6 in normalized pixel units wherever inverting errors. For ties keep the better global candidate.
* **Coarse** chooses the better of those two by pooling four adjacent errors on 16×16 pixel tiles. **Latent** uses that same 4×4 choice map to combine predicted code vectors at the corresponding grid positions, then applies the frozen decoder. Decoder receptive fields overlap.
* **All** lets all ten compete at every 8×8 patch (ties by ID). This diagnostic has a higher prediction cost. Contrast with the two-candidate case.

## Measurements

Score all methods with the existing open tests, A exact letters at +7, motion centers within two pixels at +8 (Discs food and poison, Breakout ball and paddle). Save per-checkpoint results, aggregate counts and missed detections, usage of the runner-up, how often both contribute, and visual examples with actual maps. Check final paired gains and losses against Whole. Use the four recording groups to flag uneven results. Compare the mean of six checkpoints with Whole. A spatial method is promising on a primary skill (A, food or ball) if it wins by at least 2 points on average and is ahead at least four times. Also require no more than a 2-point average loss on either other primary skill for a general recommendation. Compare Soft versus Global and Latent versus Coarse to separate spatial effects from ordinary averaging and decoder mixing. Fixed thresholds are descriptive on one run. No new seed, router training or extrapolation to long-term forgetting. A fixed map may lag moving objects.

Verify source hashes, history splits, independent selection and score recounts, code-grid decoding, map geometry and tie behavior, regenerate results or samples independently, include tests, chart, offline inspection and a video. Have two independent reviews, commit, tag, verify, push and check remote.
