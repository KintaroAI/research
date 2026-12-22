# Task 00312 · Does training on transitions damage otherwise correct routes?

[Task 00311](00311-handoffs.md) separates delivery of clean 32-frame training windows from the many windows containing a switch. Run if mature Guard passes and [task 00309](00309-rates.md) selects a successful rate. Freeze the same three visual centers. Use the shared predictor and packed update method of [task 00310](00310-packed.md). Isolate reuse of known skills from recruitment of new ones.

## Protocol

Make 32 fresh, independent films of 3,000 frames each. Use the Rapid rule process of task 00311 with new boards, phases and schedules. Alternate which rule opens the film. Keep the board continuous across every action, including changes. Only the start of a film clears the 24-frame route history and window buffer. Keep all learned state across films. Allow no update across a film boundary. Forecast from 24, learn from the following eight when observed. Freeze the same vision, use no replay, and keep Discs available as a competing context.

Use one working Transformer. Start the D slot from the selected 96k private state from task 00309, including its AdamW moments and clock. Start Discs and A from the original vm-00241 at 960k, including their optimizer state. No rule names are passed to the learner. Keep the preferred rate. Use the Guard choice recorded at the last visible frame (before seeing any target frames) as the proposed writer. Make at most one update each tick.

- **All** learns from every complete example, including those spanning a switch.
- **Pure** has access to the hidden boundaries only for skipping mixed examples. It keeps the same Guard decisions on all retained examples.
- **Matched** skips a uniformly random subset within each film, matching Pure's count exactly. Use a fixed random seed. This control needs the count in advance. Neither control is proposed for deployment.

No changes to the selection, optimizer or inputs between arms. Record the mixed and pure counts by destination, including any motion contamination. Record initial and subsequent skill scores on the original open suite at 500, 3k, 6k, 12k, 24k, 48k and 96k training ticks, with individual histories routed by nearest mature key. Recount forced scores and suffix choices. Report change from the shared start. Keep the closed exam sealed. Scores on the training films are outside this test of retention.

## Decision

Compare All against Pure on the mean of the last three joint readings. Call transition interference substantial if Pure retains 60% joint, 80% D and 45% food at all readings, All trails Pure by at least five points on that mean and Matched also trails Pure by at least five. Report smaller effects. Call unrestricted reuse satisfactory on this stream if All meets all floors throughout and trails Pure by at most two points at each of 24k, 48k and 96k. Otherwise treat the result as inconclusive for reuse or a failure of the clean control. Report any later recovery.

Reconstruct every board, switch, choice, skip and clock. Verify shared weights and inactive state. Require identical starting forecasts and equality of All and Pure through their first different update. Independently replay the first 500 ticks with a separate optimizer for each arm. Stop on invalid state or integrity failure. Keep every reading for failed arms. This is one stream of new orbits, two already trained rules and known film starts. No claim of learning the original routing from these observations.
