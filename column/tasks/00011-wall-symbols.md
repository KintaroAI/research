# 00011 — Can competitive cells learn an efficient one-symbol code?

**Date** 2026-12-27

## Goal

A cursor has a neighboring square on each side. Each may contain a wall. One cell
can see the squares, another must predict whether a Left or Right command will move
the cursor. The sender must commit to a single discrete symbol before the receiver
gets the command. Can a code learned by local competition reach the channel limit?

## Method

- Use a 3×3 board with a fixed center cursor, two independent wall bits on its left
  and right, plus four independent decoration positions at the top left, top center,
  top right and bottom center. Use all eight even-parity decorations in training
  and the eight odd ones for frozen tests. Cross each with all four wall states and
  both commands. The decoration split withholds layouts, leaving familiar wall pairs.
- A local sender sees the two neighbors. A wider sender also sees the top center as
  a nuisance feature of equal weight. Keep everything else fixed. For two or four IDs,
  recruit one prototype per new input until the channel fills. Thereafter only the
  nearest prototype learns by a running mean. Ties favor the earliest symbol.
  Symbols follow order of discovery. No rule target, command or feedback reaches
  the sender.
- The receiver sees only the emitted ID, restores two wall bits, then receives the
  command and predicts the move. It keeps separate majority counts for each bit per
  ID and the move result per ID and command. Ties predict a clear tile or a move.
  The simulator supplies training targets only after both predictions. Keep versions
  pooled over all IDs for silence. No receiver state carries recent observations.
- Use seeds 0 and 1. Shuffle 64 balanced training episodes per sweep with the same
  order across arms, for 16 sweeps. Score frozen after 1, 4 and 16 sweeps. Report live
  results separately. No retries or tuning.

## Limits, interventions and decision

For a fixed decoration, the four hidden states need four different two-answer vectors.
At most K can be exactly correct using K symbols. Each remaining state costs at least
one of its two move answers. Thus K=2 can reach at most 6/8 moves and 2/4 exact wall
pairs, attainable by sending one side. K=4 can reach 8/8 and 4/4. Silence permits 4/8
and 1/4 by balance. Verify the limits independently by exhaustive code enumeration.

On held-out boards test genuine symbols, silence, all four equally weighted donor
states independently of the true walls, and both walls hidden from the sender.
Swap in the symbol for the state with only the requested square reversed, then only
the other square reversed. Measure move flips and reconstruction changes. Receiver
inputs besides the single ID stay fixed. Check both commands on every layout.

Stop on leakage, failed chance controls, a violated bound or mutation during tests.
For a positive result the local sender must reach both limits for both widths and both
seeds at sweep 16. With four symbols the move must always flip on requested changes
and never on other changes, and the reconstructed pair must change only at the
intervened square. Score the wider sender separately as a stress test. Report negative
results, imbalance in which side gets transmitted and limits of the layout split.
