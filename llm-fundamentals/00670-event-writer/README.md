# F670 · Can the writer learn to keep one event?

**In progress** · [Plan](../tasks/00658-event-writer.md) · [Campaign](../../EVENT_SUMMARIES.md)

Can a shared, two-slot recursive Transformer trained for complete event recovery handle new people combinations, grammar and positions?

Use the exact F668 token sequences and labels. Replace reconstruction with a learned event-specific writer. Use no pretrained language features. Each call sees eight embeddings or the four ordered summary vectors of its two children. Pass two width-64 FP16 vectors up each edge. No skip path across the bottleneck.

## One supervised candidate

Use a shared two-layer bidirectional Transformer with learned summary queries, input positions, and separate leaf and parent indicators. Use a linear three-field readout on the final message. No depth, identifiers, role hints or question at inference. Jointly train the writer and readout with the F668 role labels. Test known vectors, swapped labels and the first-mention shortcut. Confirm finite gradients and identical answers after storage at every depth. Stop on an invalid input, broken gradient or scoring control.

Sample a length uniformly per step then 128 rows from that length. Use AdamW at 0.001 for 8,000 steps with seed 670, warm up for 200 steps, then decay to 0.0001. Record 500 and 2,000 as development readings. Report the final checkpoint without selection. Use [the fixed event gates](../../EVENT_SUMMARIES.md), including all four permutations, and measure raw root similarity separately as in F669. Check all saved answers independently. Keep confirmation actors sealed. Report per-template, depth and position failures and vector collapse.

This tests a design as a whole. The writer, payload width, loss and readout change from F668. No single-factor attribution to one of these is warranted. If the new construction fails, try pretrained contextual word features before teaching that construction. Cap this study at 60 minutes.
