# Task 00214 · Does selecting the same half for prediction and learning protect skill?

**Approved for vm-00199 · 2026-12-18.** Extend [vm-00197](../00197-fixed-mask/README.md) to inference. Breakout always reads and trains A. Discs always reads and trains B. The caller supplies the true world, including on the first observation, during replay and on every forecast. Each world has its own disjoint set of effective weights. This sacrifices direct transfer through shared weights and requires a known world at inference.

## Procedure

Use [task 00211](00211-fixed-mask.md)'s exact seed-211 partition, including biases and normalization scales, for both training seeds. Use the archived bits from vm-00197. Multiply the weights by the binary mask before all forward computations, including the target encoder. Inactive scalars contribute zero. Keep the original initialization for active scalars, without rescaling. Keep both sets of learned values, moments and clocks. Independently validate zeroing, updates and a checkpoint reload, with no changes to the other world's output on a switch.

Start from scratch and match both archived controls on initialization, raw streams, replay draws, optimizer settings and order. The worlds alternate every 2,000 ticks for 240,000 ticks, starting in Breakout for seed 1 and Discs for seed 2. Use the same joint Eight objective, replay and AdamW as vm-00197. Each half gets 119,969 updates. Compare Routed to Split (learning mask only) and Ordinary (all weights updated, vm-00193 Short Live). Run only the two new Routed lives. The comparison to Split changes the forward path during both training and testing.

## Decisions set before training

1. **Isolation.** The active weights, optimizer state and deterministic prediction for one world must stay identical across a complete visit to the other world. Validate all visit boundaries. At the six planned snapshots check zero inactive coordinates and compare identical-input scores for each pair's first world across the intervening visit. Any violation invalidates the test.
2. **Useful forecasts.** Apply task 00211's rule to the two controls. Require a lead on the same retention skill against both and no detected deficit on any of the four primary scores against either control. Report separately whether both retention skills qualify. Exact isolation can coexist with weak predictions.

Measure +16 ball and food accuracy within two pixels on all 256 starts of recordings 1001 and 3001–3003. Count missing detections as failures and leave 2001 closed. Evaluate both worlds at 158k/160k, 198k/200k and 238k/240k using the mask of the evaluated world, independent of the world just trained. Report recent and retained accuracy separately. Average cycles equally. A lead needs at least three percentage points for both seeds in at least three common recordings. Reverse for a deficit. Otherwise the comparison is unresolved. Check +8 and +32, missing objects, food centre and painted area, per-seed and per-cycle scores, each cycle omitted and the final pair. Use the same seed 1 examples as vm-00197. Include its separate final-pair reconstruction diagnostic on 1001.

With strictly disjoint weights, protected predictions can be identical because the model has no opportunity to change them. The first phase of each pair has 2,000 fewer ticks of exposure for the second world. Compare matched exposure for the same model before interpreting any phase difference. One partition and two seeds with different starting orders make this a pilot.
