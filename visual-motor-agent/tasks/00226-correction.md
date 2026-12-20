# Task 00226 · Can competing experts correct a frozen predictor?

Plan before implementation, 2026-12-20. The owner approved the follow-up to vm-00210. Train one new arm with seeds 1 and 2. Keep the final recording closed.

## Method

Start each seed from its vm-00207 Dense checkpoint at 60k. Freeze every parameter, including the encoder and decoder. Ask the same predictor to forecast eight frames from 24. At each of the 16 locations concatenate the latest input code and the two forecast codes. A learned linear gate chooses the two highest scores among 20 local experts, weighting their contributions by a softmax over the pair. Each expert has a 192-wide hidden layer and predicts an additive change to both forecast codes. Initialize the output projections to zero. Train the gate and selected corrections together through latent and decoded pixel MSE with the vm-00207 load penalty. The gate sees no future truth. Check the frozen state at each save and exact agreement at initialization.

Repeat Dense's 60k training video and replay indices exactly. This is extra capacity and a second pass over familiar training footage. Save at the same nine ticks and read the six saves from 35k through 60k. Roll the corrected codes forward four blocks with no more observations. Compare against the original 60k predictor with corrections off throughout. Require reproduction of its archived forecasts. No changes based on interim outcomes.

## Intervention and readings

Record the normal schedule and verify identity replay. Repeat vm-00210's four spatial cycles on all 16 routed tiles within each forecast block and clip, with common random priorities across seeds and checkpoints. Here one pair covers both future codes. Move ordered pairs together, keeping the original destination's rank weights fixed. Each shuffled prediction advances its own corrected history. Check exact pair counts, measure actual pair changes and expert use. The normal schedule supplies information from earlier normal predictions, never from the true future.

Primary measure is individual correct-shade accuracy within two pixels at +16 on unseen combinations 3–5, 128 regular starts on each of 1001 and 3001–3003. Average equally over recordings, combinations, six saves and (for shuffles) four draws, per training seed. Require at least two percentage points in both seeds for useful corrections over Dense and separately for useful assignment over shuffling. Also read +8 and +32, joint scores, crossings and nearby targets, matched wins and losses, checkpoint and draw variation. A shuffle penalty can measure spatial coordination. It cannot establish specialization by motion law. If corrections help without an assignment advantage, propose a shared correction of matched active width.

## Additional question during training, before scoring

The owner asked about retention independent of specialization. Add an observational check on the same checkpoints without changing either training run or the comparison above. The first appearance assignment stops appearing in fresh examples at 20k. Compare its +16 accuracy at 20k against the six late saves and 60k with corrections enabled. Also check assignments 1 and 2, which begin after 20k, and the frozen baseline. Use the same four open recordings and regular starts. Count the fraction of replay examples from the first assignment after the change. Keeping within two points of the switch on both seeds is a descriptive retention check under replay. The frozen model already saw all three assignments, so this cannot establish retention of new skills without replay.
