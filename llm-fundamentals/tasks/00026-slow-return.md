# 00026 · Wake the stored model slowly

**2026-12-27** · [F00039](../00039-slow-return/README.md)

F00038 routed every training batch to the matching model. The saved copy lost ground
while training on its own source. Reduce only that model's maximum learning rate
from 0.001 to 0.0001. Keep its local 64-update warm-up and fresh AdamW. The live
branch still resumes at 0.001 with its optimizer. Neither receives a source ID.

Reproduce the four F00038 continuations, loss-based choice after each completed
batch, single update, and causal probability mixture. Verify the full schedule
and the saved-model digest. The uninterrupted controls should match exactly until
a saved-branch win. Use F00037 Keep as the identical primary reference. Report
the paired changes from F00038 including individual model scores, update counts
and timing.

Keep every F00038 limit. In both return orders require at least 0.03 bits per byte
saved over both visits, no more than 0.03 cost on either first eight, on either
held-out probe after each return, or across the uninterrupted control. Stop on
any baseline mismatch. No search over rates. A pass justifies testing many
switches with fewer observations per update. If the main failure persists,
check the distinction between retaining an average and updating it in place.
