# F294 · Can a reader tell which part of a summary to reopen?

Freeze [F279](../00279-subword-depth/README.md)'s terminal Trained reader on the same 3090. Use all 512 open report blocks of 256 IDs from F257. Keep the original five-level tree intact. No fitting, calibration on answers or closed exam. The primary test is whether uncertainty locates useful detail. A separate comparison asks whether reading the root first is worth the extra packet.

## Decide before opening

1. Read a genuine 256-ID packet. Descend freely from those bytes alone. For each output position compute the largest softmax probability and Shannon entropy over all 10,000 ordinary IDs in FP64. Divide the text into four ordered 64-ID quarters.
2. Before accessing any detail packet, rank quarters by the **sum of one minus the largest probability**. This estimates mistakes if well calibrated. For a secondary rule rank by summed entropy in bits. Neither sees targets, child predictions, example IDs or future rewards. Keep the initial ranking at every budget.
3. Fetch zero through four true 64-ID packets in that order. Decode each independently and replace only its corresponding text. Charge every packet, including the root even when all its outputs have been overwritten. Maintain a deterministic physical trace with earlier positions breaking exact ties. For scoring average all subsets tied within 1e−9 of the cutoff, including for exact-block recovery.
4. Repeat as a secondary test starting from two genuine 128-ID packets, then fetch zero, one or two 64-ID packets. Again rank before seeing children. No dynamic rerouting.

Report token accuracy, exact eight-ID leaves, exact quarters, exact blocks, correct IDs gained and lost, choice frequencies and uncertainty versus realized mistakes. Compare to uniform sampling of k distinct quarters analytically, every fixed subset, choosing least uncertain first, and applying the probability rankings from a block half a panel away. Substitute unrelated detail bytes from that same offset as a damage test. An oracle ranks actual **net** gains including spoiled correct IDs and is never deployable. Report the fraction of oracle improvement over random captured when defined.

## Equal cost

Each packet is 1,024 bytes. Compare these fixed ways of covering **all** 256 IDs without an earlier preview.

| Packets read | Fixed coverage |
|---:|---|
| 1 | Original root |
| 2 | Two 128-ID packets |
| 3 | Keep either half at 128, use two 64-ID packets for the other |
| 4 | Four 64-ID packets |
| 5 | Split any one quarter into two 32-ID packets, keep the other three at 64 |

The primary adaptive bank must retain 5,120 bytes per block before index or model costs. The complete comparison bank also retains half and 32-ID levels. Record payload bytes read separately from bytes retained. With fixed contiguous addresses no per-record lookup table is needed. Compare against actual lossless 14-bit packing of all 256 source IDs (448 bytes) and ordinary uint16 (512 bytes). This tests retrieval usefulness, not competitive text compression.

## Decision and safeguards

Primary is one 64-ID fetch after the 256-ID root, ranked by estimated mistakes. Require at least one percentage point overall token gain over uniform, with positive paired 95% lower bounds over uniform, each of the four fixed-quarter policies, the half-panel ranking and stopping after the root. Report superiority at equal bytes only at a given budget with positive paired lower bounds over **every** fixed coverage above for that budget. Use 5,000 paired resamples of whole 256-ID blocks, seed 2791. Other results cannot rescue a negative primary. One reader and reused open fragments limit interpretation.

Bind verified F257, F263 and F279 data and model code. Check true packet replay at all four lengths, rank isolation, ordered detail handoff, donor replacement, the zero- and full-fetch endpoints, analytic probabilities, ties, negative gains, exact source packing and fixed coverage on synthetic fixtures. Save the original packet bank, greedy choices and uncertainty reductions. Before scoring verify the selected payloads and choices against the original F279 paths. Rebuild in a fresh process using an independent FP64 reduction, tolerance 1e−9 for uncertainty and 1e−5 bits against prior correct-choice losses. Independently recount policies, frontier costs and the primary decision on CPU. Stop on failed checks, nonfinite values, mismatch or any command over 20 minutes. Provide an offline HTML viewer for the eight fixed rows 1, 65, 129, 193, 257, 321, 385 and 449 including unsuccessful openings.
