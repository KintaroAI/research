# Task 00295 · Can the observed frames also assign updates?

[vm-00279](../00279-suffix/README.md) tested two frozen snapshots. Start here with identical copies of the A and Discs predictor from vm-00241 at 960k. Can their own errors separate them and protect the old skills as they learn? Which costs more, choosing badly at test time or overwriting a skill during training?

## One comparison

One seed, frozen vm-00222 vision, inherited optimizer state and default AdamW rate 0.00003. Each visit uses new 500-tick episodes. Each episode has 469 consecutive updates, one per complete 24 + 8 window. No replay or changes to the Transformer. The predictor sees no world ID. The stream supplies episode boundaries. Choose once from the first 24 observed frames before any updates, then hold for the episode.

| Arm | Writable Transformers | Update assignment |
| --- | ---: | --- |
| Single | 1 | All to one model |
| Random | 2 | Independent fair coin each episode, fixed draw 295 |
| Error | 2 | Lower observed error, ties to the first copy |

Error uses vm-00279 unchanged. Each copy predicts observed frames 17–24 from the first 16. Minimize mean squared latent plus mean squared pixel error. Keep the unselected model, moments and clock unchanged. Deployment on open tests makes a new error-based choice for each history in **both** pairs. Also force each copy alone to distinguish routing errors from model errors. Compare to the same two copies with an informed choice fixed per world at each reading, choosing that world's more accurate copy (food on Discs). This diagnostic uses the answers and cannot be deployed.

## Stream and readings

Use 96k D (episodes 0–191), 240k Discs (960–1439 of the extended recording), 240k A (1920–2399), then 240k D (192–671). The initial D visit repeats Standard from vm-00250. Compare Single to its saved weights, moments, clocks and losses. Check all input hashes, absence of overlapping boards, frozen vision and update accounting. Abort on leakage, incorrect clocks, any change to an idle model, parity failure or nonfinite values. No stopping for a low interim score since the question requires seeing the return.

Use the open 128 boards at seven ages and four Discs recordings. Score before training and at 500, 3k, 6k, 12k, 24k, 48k and 96k after each switch, also at 120k, 192k, 216k and 240k of the longer visits. No feedback from these readings. Use A and D at +7, joint correctness on their 13,349 conflicts, and food and poison at +8. Report the first 24k and 48k checks and retention at visit ends **before** the next visit trains. Include per-visit assignments and the time course, including any recovery. Do not open the closed exam.

Advance if Error passes 60% joint, 80% D and 45% food together at every visit end and gains at least ten points of mean visit-end joint accuracy over both controls. Also report the worst readings after first acquisition. If the pair fails, compare the informed and forced scores, trace which updates a failing copy received, and choose the next mechanism accordingly. The split is a look on one sequence and doubles the parameter budget over Single. A pass with marked temporary forgetting still needs work.
