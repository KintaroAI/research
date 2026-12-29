# F176 · Which layer needs a more precise summary?

**29 December 2026** · [F175](../00175-search-reader/README.md) · [F174](../00174-search-routes/README.md) · [F164](../00164-sparse-layers/README.md)

F175 lost about 0.061 bits/byte against full attention on both
8,192-byte readers. F174's mean summaries had their largest relative
errors in the first layer. At this layer, before the first interaction
between positions, a key is a function of just a byte and position.
Averaging dissimilar characters together could discard more than
averaging examples of the same byte. Test this before any new training.

## Two comparisons

Reuse F175's two frozen Dense starts, FP32 4090, the same first 16
F146 report rows and all Full, Mean+ and Recent+ arrays. No closed
exam. Identical inputs and next-byte targets. For the first comparison
start from Mean+ and restore full attention in only layer 1, 2, 3 or 4.
These are quadratic diagnostics. Rank by recovered bits per byte.
Declare a first-layer bottleneck only if restoring that layer is best
and saves at least 0.015 on each start (a quarter of the F175 loss).

Independently test a bounded alternative to a dense first layer. Keep
the current and preceding blocks exactly as before. For each older
prefix use at most 256 bins. Each bin keeps count, summed keys and
summed values. Use their means plus the log count in attention and
mask empty bins. Group by byte identity (Byte) or by position modulo
256 (Position). The latter is deliberately content-blind. Use the
same-sized tensors and include all remote bytes exactly once. Fewer
distinct byte values can mean fewer occupied bins. Use no leaf reads
in the first layer for either control. Leave the remaining three layers
at Mean+. Include Byte with Recent+ in layers 2–4 to isolate search.

This keeps O(T) first-layer arithmetic and storage at fixed vocabulary
using prefix accumulation and a fixed-size local window. It assumes
a byte vocabulary. It does not give general semantic classes.

## Controls and decision

Check original inputs and results by digest. Require both Full
and Mean+ to reproduce F175 row zero within 0.00001 bits/byte on
both starts. Verify bin counts, no future contribution and agreement
of the first layer with a separate explicit FP64 grouping on actual
heads within 0.0001. Show exactness on equal-key groups and a detectable
output difference on damaged group membership. Require suffix edits
to have no effect above 0.0001 at earlier logits including the same
block across all seven configurations on both starts. Recheck on
model, input, policy, precision or scorer changes. Stop on failures,
nonfinite output or 25 minutes of compute.

Report loss, next-byte errors, last quarter, peak memory and elapsed
seconds. Use 10,000 paired bootstrap resamples over rows, seed 176.
A useful bounded repair must stay within 0.05 bits/byte of Full
and improve over both Position and original Mean+ by at least
0.005 on both starts with positive lower 95% bounds. Apply the
same 0.005 gain and lower-bound test to Byte versus Byte with
Recent+ before attributing success to search. Both criteria are
needed for a combined pass. Opposing starts are inconclusive.
If the first layer is rescued but little difference remains between
the two routes, test balanced detail retrieval separately.
All measurements use previously inspected open text. Confirm any
promising layout on fresh rows in a subsequent comparison.
