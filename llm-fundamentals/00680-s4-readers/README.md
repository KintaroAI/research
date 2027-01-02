# F680 · Do the name failures survive a different reader?

**In progress** · [Plan](../tasks/00668-s4-readers.md) · [Campaign](../../S4_EXPANSION.md)

When S2 is hidden, why can the recovered text be correct while a previously perfect role reader chooses the wrong person?

Use F678 and three replicas of its supervised reader on the frozen F321 S2, all four frozen F679 parents and the existing open study rows. Keep the confirmation stories and actor pairs untouched. The concentration on Billy and Bob was discovered on these study rows.

## Reader dependence

Use only F678 familiar wording. Fit three replicas with the same 20,480 original training rows and architecture as F678, changing only initialization and sampling seeds to 6801–6803. AdamW at 0.001 with 0.01 decay, 3,000 updates, batch 256. No restored messages during fitting. Keep all final weights. Require 99% complete transfers on the original 6,144 study rows, at least 95% accuracy identifying each name in its correct role, and at most 1% correct on reversed roles before interpreting each reader. Require at least two qualified replicas. Verify F679 predictions and original reader before any new training.

Report exact triples, errors per true name and earliest versus later mention. Each name participates in 384 familiar transfers. Measure the drop for the worst name in each arm and the number of readers with a greater than five-point drop **on the same name**. Treat three or more qualified readers (including the original) failing on the same name as repeatable for this fixed parent and panel. Separately test intact inputs. Report whether a failure persists on perfect text. These are reader replications, not new parent seeds.

## Diagnose the disturbance

Feed the original first vector with the recovered second, then vice versa, as interventions only. Compare to a matched-size perturbation of the true message. Randomize only its displacement direction in the plane orthogonal to each original slot, preserving cosine, with four fixed draws shared across methods. Include decoding and writing S2 again as a slower deployable control. Keep all observations paired. Check that the name and direction counts agree with direct mention-position scoring. A mismatch with one or even several probes cannot demonstrate erased information when the words survive. Cap at 20 minutes.
