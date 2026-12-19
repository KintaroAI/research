# Task 00210 · Can repeated visits build a lasting shared predictor?

Approved 2026-12-18. [vm-00196](../00196-returns/README.md) follows [vm-00193](../00193-cadence/README.md). The questions are whether gains persist to a million ticks, which intermediate averaging rates keep both skills, how long a visit can be and whether a slow copy can help steer ongoing training.

## Runs fixed before training

Use the same Eight configuration, initialization, scripted worlds, CUDA settings, optimizer and objective as vm-00193. Generate a continuous 500,000-frame stream per world and seed. Verify that the first 120,000 frames and all corresponding draws match vm-00193. Never loop the old images. Each world pauses during a visit to the other. One update per valid tick uses its newest 32 frames and seven uniform draws from complete windows of that world so far. No world label enters the network. Use two training seeds, 1 starting in Breakout and 2 starting in Discs. Starting order and seed remain confounded.

- **Return** alternates every 2,000 ticks for 1,000,000 ticks. Measure Live and passive averages with half-lives of 1,000, 2,000, 3,000, 4,000 and 7,000 optimizer updates. Initialize all copies at birth, then move each toward the updated Live weights in float64. Check the early Live, H1000 and H7000 snapshots against vm-00193 Short.
- **B100, B250, B500, B1000** alternate every 100, 250, 500 or 1,000 ticks for 240,000 ticks each. Use the same averages. Compare to the corresponding first 240,000 ticks of Return. Include the prior every-tick scores as descriptive context.
- **Feedback** alternates every 2,000 ticks for 240,000 ticks. Start slow S at the same initialization as Live W. AdamW makes a provisional update U from W. Move S toward U with a 3,000-update half-life. Then decay the residual by setting W to S + 2^(-1/7000) × (U − S) for the next prediction and gradient. Use float64 for the transfer and cast W to float32. Keep optimizer moments across switches. Score Live and S separately. The transfer also reduces the residual. 7,000 describes only the additional decay. Compare to Return Live and H3000 at matched ticks. No reward pulses or activity regulation in this batch.

## Evaluation and decisions

Save the end of each phase of the cycles finishing at 160k, 200k and 240k. Return also saves cycles finishing at 480k, 720k, 920k, 960k and 1M. For block size b, evaluate at cycle end minus b and at cycle end, grouping by the world most recently visited. Only the second has exactly equal exposure. Use the same four open recordings per world, 1001 and 3001–3003, and the 256 fixed starts per recording. Never open 2001. Primary accuracy is the fraction of visible ball or food targets within two pixels at +16, including misses. Also report +8, +32, missing detections and alternate food centre readings. Freeze training for each forecast. Use training seed 1 and the first four regular starts of recording 1001 in each world for illustrations.

Use equal recording and cycle weights. A lead needs at least three percentage points on both seeds in at least three common recordings after averaging the designated three cycles. Reverse for a deficit. Otherwise unresolved. A retention gain means a lead on at least one skill after the other world and no detected deficit on any of the four phase and skill combinations. Show both seeds, each cycle, the endpoint and each leave-one-cycle-out decision. These are exploratory comparisons. An unresolved difference does not establish equivalence.

1. Compare late Return (920k, 960k, 1M) with early Return (160k, 200k, 240k) at matching views. The main persistence question is a lead for H7000 on balls after Discs with no deficit elsewhere. The middle cycles show the trajectory.
2. Compare each passive view to its own Live early and for Return also late. Compare H2000, H3000 and H4000 to H1000 and H7000 on Return. Report the retention rule for each pair.
3. Compare each shorter interval to Return early at matched views. Focus on Live and H1000. Report retention against the 2k schedule and absolute scores alongside the every-tick reference.
4. Compare Feedback Live to Return Live and Feedback H3000 to Return H3000 early. The main test is retention for Live, since those weights drive subsequent learning. A gain confined to slow weights alone does not satisfy that test.

Run all twelve lives in full. No change to the design on interim scores.
