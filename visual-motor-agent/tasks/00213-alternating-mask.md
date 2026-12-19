# Task 00213 · Does updating half the weights help without world information?

**Approved as a separate parallel experiment · 2026-12-18.** Compare Alternating with Ordinary in [task 00211](00211-fixed-mask.md). Use its fixed partition and update AdamW for A on odd valid updates, B on even ones, starting with A. Maintain a single count through world switches. Each half receives 119,969 updates across both worlds. Both halves always contribute to predictions. Keep this run independent of vm-00197, including model, optimizer, evaluation and output files.

Use the same two seeds, 240k ticks, 2k visits, training checks and six checkpoints as task 00211. Compare to the archived vm-00193 Short Live runs on all starts from 1001 and 3001–3003, keeping 2001 closed. Use task 00211's rules for ball and food accuracy at +16, including both visit orders and three cycles. Call alternating updates promising on their own if they lead Ordinary on either retention measure with no detected deficit on any of the four measures. Report both retention measures and the same sensitivity checks independently. Only vm-00197 will use these results as a control for assigning updates by world.

The comparison to Ordinary changes the number of updates per weight and which examples each weight learns from. It cannot isolate the effect of the switch frequency.
