# Task 00337 · Protect the most changed, sensitive coordinates

[The previous E stream](../00318-competition/README.md) gave every E update to D's writer after the initial pause, quickly overwriting D. Can a small fixed plasticity mask allow a single slot to learn both rules? A fourth slot helped on a visually distinct stream, so challenge a full bank on similar-looking data.

## Protocol

Use exactly the same three occupied slots from vm-00317, recording, writer proposals and visual centers from vm-00318. Reconstruct the actual writes with the same 31-tick pause. Use the shared frozen matrices, frozen vision, full inference and same 0.00030 AdamW rate. Once at the start, score each private coordinate of slot 2 by the magnitude of its change since vm-00241 times the square root of its inherited Adam second moment. This heuristic measures recent gradient scale and accumulated movement. It is not a direct measurement of functional importance.

Freeze the highest-scoring half of each vector, including both optimizer moments. Use descending stable order. In a matched control freeze a uniform half per tensor using NumPy seed 335. Keep one shared optimizer clock per slot. Use no historical examples, switch signals, labels or new predictors.

## Decision

Compare the visual reader at 0, 500, 3k and 6k. Inspect forced predictions and error-based selection separately. Continue both to 12k, 24k and every 4k through 48k if either arm reaches 60% A+D joint, 80% D, 80% E and 45% food at 6k, or ranked beats shuffled on D by at least five points with E at least 70% and no more than five points worse than shuffled. Require all four floors at each of the seven late readings to count as success. Keep the closed exam sealed. Validate choices, clocks, fixed values and moments, the first 1,000 ticks, sampled forecasts and all open scores.
