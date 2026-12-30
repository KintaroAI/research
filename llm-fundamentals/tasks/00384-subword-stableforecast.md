# F396 · Can forecasts improve while old messages keep working?

[F373](../00373-subword-scales/README.md) trains the same prediction
heads on child and parent messages. Its preliminary result suggests
that better parent forecasts make old whole roots unreadable.
Wait for verification. Compare two ways to protect the archive while
learning both resolutions. This test concerns one change of writer.

## Preserve the same record

Use the [F354](../00354-subword-relative/README.md) Split student
and teacher. Reuse F373's 196,608 windows, altered copy inputs, clean
forecasts, two-level loss weights, optimizer and 12,288-step schedule
exactly. Reuse verified Both as the live control. No tuning.
Run the following, in order.

* **Practice** adds 0.25 times the current reader's cross entropy
  on a second 64-subword root made from the same altered inputs
  with the original frozen F354 writer. Only the root crosses
  to the live reader. Like [F320](../00320-subword-tworeaders/README.md)
  this uses extra compute and can change clipping. Unlike F320
  this targets compatibility through all three recursive levels.
* **Fixed** freezes the entire F354 tree from the beginning. Run
  the Both objective, allowing only the shared projection and
  direction heads to learn. Keep the EMA teacher update. It starts
  slightly different from the student. The reconstruction term is
  constant with respect to trainable weights.

No historical example log. Retain logs and one terminal checkpoint
per condition. Keep F373's early stop at 4,096 if both that and
2,048 have token accuracy below 90%. Stop a failed condition and
report it as a miss. Do not select validation checkpoints.

## Questions and decisions

Test complete 64-subword messages written now and original F354
messages for the same 2,048 F373 examples. Count losses of initially
intact messages and repairs to initially faulty ones separately.
Use only the original packed bytes for the old read. Check the
16-ID and 32-ID touching and gap-16 permutations in F373 with the
same direct forecasts and validation normalization. No decoding of
text for order. Report matched changes against Both at each level
and against Fixed for Practice. No new exam.

Require Practice to retain 85% of original whole roots overall,
85% of fresh ones, 45% exact touching order for four child
fragments and 40% for four direct parents. Also require both
order scores to stay within five points of Both with paired 95%
lower bounds above −5 points. Test Fixed separately by the
same thresholds. Point misses are negative and interval misses
alone inconclusive. Use F359's 5,000 paired draws by story.
Include token recovery and gap scores as diagnostics.

## Check first

Require the verified F373 Both success, replay all four frozen
baseline ordering score arrays and confirm F354 old-message
identity and the archived Both old and fresh reads. Verify
training arrays and update schedule by fingerprint. Check the
loss terms and gradients independently on the pilot batch,
confirm the starting loss agrees with Both, and ensure the extra
frozen tree and Fixed weights never change. Verify old-root loss
against a separate read of the root bytes. Rebuild all scores
from saved checkpoints in a fresh process. Independently count
copying, sorting, paired intervals, losses and decisions on CPU.
Stop on a failed setup or mismatched replay. Allow 72 minutes
per stage within the campaign budget on GPU 0.
