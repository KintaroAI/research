# Task 00238 · Four Transformers on Breakout, Discs and printed Shakespeare

Repeat [the 246k three-world pilot](00235-three-worlds.md) with four newly initialized Transformers instead of 20. Use the [vm-00222](../00222-duration/README.md) shared 80k encoder and decoder, frozen throughout. Use seeds 1 and 2, the same 500-frame episodes and world order as vm-00220. Run no additional arms. This changes both bank size and visual weights from the earlier result, so a difference from that baseline cannot isolate either one.

## Method

Keep three equal incumbents. Every 16 ticks the only inactive ID forecasts alongside them without learning. Eight ticks later, after the original trio learns on the completed window, compare all four individual pixel errors. An outsider with a strictly lower error than the best replaces that exact incumbent, and one with strictly higher error than the worst replaces the worst. Otherwise the trio remains. Predictors use independent weights and fresh private AdamW moments and clocks. Check that these are the first four initialization draws of the corresponding earlier bank. At the initial tie, the lowest two and highest ID select 0, 1, 3.

One update per incumbent on each newest 32-frame window. No replay. Keep the first 24 frames as context and forecast the following eight jointly. Episodes have independent histories. The team persists across boundaries. Alternate the worlds every 2k, ending each triple on Text. Withhold Text at 180k for 60k and evaluate at 240k before the first returning example. Finish with 6k Text ticks. Use the original open recordings and exactly the same evaluation starts. Verify all input prefixes, initialization, optimizer parity, contest outcomes, forecasts and controls.

## Decisions

Retain all saves, measurements and two-point criteria from task 00235. Test next-character accuracy at 180k against both copying and the most frequent character, then separately against the bigram. Check non-whitespace and clearly drawn hits. Compare Breakout ball and food at +16 at each save with this run's own untrained score. Call motion progress on a world if the deployed 180k team beats that reference by two points in both seeds. Include +8 and +32. Report the earlier 20-model result alongside each primary metric.

Measure winning and active shares for all four IDs by world. Re-evaluate the three most frequent winners per world from 150k–180k on every world. Any two possible trios now share at least two members. Require the same two-point advantage over both alternatives in both seeds. Keep the original team alongside the deployed team in the withdrawal and return tests. A claim of text forgetting requires prior acquisition. Include paired counts and video. The final exam stays closed.
