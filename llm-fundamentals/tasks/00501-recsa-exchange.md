# F513 · Exchange entire Search16 schedules between independent inputs

In [F508](../00508-recsa-width/README.md) Search16 beat Recent16. Did it need the right reader's content to win or would another equally broad search do?

## Intervention

Use the identical frozen F508 DenseLong model, FP32 and original positions, 384 open Lead 4K stories with both edits and 64 ordinary 4096-prediction windows. Retain the Search16 opening rule. For each story i give it the schedule of (i + 192) mod 384, keeping edit side fixed. For windows use +32 mod 64. Compute the entire untouched donor trajectory independently. Replay its selected nodes and omissions at each original position, layer and head. Recompute scores, weights, values and outputs using only the recipient model state, including all layers after the first. Preserve group lengths, coverage and the mandatory current path. No adaptation or fitting. Score at the recipient's original query, even if its donor would answer elsewhere.

## Decisions

Primary alignment success requires Search16 to get at least 20 additional strict pairs over the exchanged schedule and a positive lower paired 95% bound. Separately require at least .01 bits saved per ordinary target with a positive lower bound. Point misses are negative, bound-only misses inconclusive. Use 5,000 paired PCG64 resamples seeded 5131 over the 192 whole story swap pairs or 32 whole window swap pairs. Include Full and Recent16 comparisons, retained Full wins, top choices, cue openings and costs. No speed claim. A difference identifies trajectory-specific benefit, without isolating the best routing layer or explaining the kind of information used.

## Setup and verification

Check prior archives, exact reader inputs and target prices and minimum 192 Full wins. Validate current access and prefix coverage, hidden suffix isolation for both sides, schedule transfer between distinct documents, self-donation, original prices and choices on a subset, and decision boundaries. Stop on a mismatch. In the main comparison require exact Search16 prices, decisions and answer leaves on all inputs, identical valid and padded work, frozen parameters and deterministic fresh replay. Independently audit scores, openings at the query, work and verdicts on CPU. Keep the closed exam sealed.
