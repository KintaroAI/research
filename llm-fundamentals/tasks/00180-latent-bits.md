# F192 · How small can the stored message be?

**29 December 2026** · [F190](../00190-latent-message/README.md) · [F191](../00191-latent-recipient/README.md)

Freeze the sender, reconstruction decoder, new recipient and source.
Only change the precision of the 256 numbers saved for each group.
This is a paired diagnostic on the same open F191 sample, without
training or choosing a precision on a fresh test.

## Procedure

Use Ordered only, FP32 as reference, IEEE half and fixed 8, 4, 2
or 1 bit scalar quantization. Use training row zero within the
F190 material to estimate per-coordinate mean and population
standard deviation. Share those two tables across all messages
at a cost of 2,048 bytes. Use uniform mid-rise bins over ±4, 3,
2, 1.6 standard deviations respectively, including clipped tails.
These fixed choices make the sign reconstruction ±0.8 SD at one
bit. No per-record side channel. Pack, save and reload the payload,
check byte counts and compare with an independent bit reader.
Use only metadata shared with the reader.

Verify F191 predictions, input hashes, decoder isolation, code edits
and a synthetic bit packing fixture before running. Score the same
2,179 unseen and 14,205 seen groups separately, plus all 16,384
groups. Measure byte and exact recovery, state reconstruction error
relative to a constant and costs. Report actual packed sizes and
the effect of reassigning messages. Use FP32 arithmetic on read.
Run on the 4090. Stop on failed admission, nonfinite results or five
minutes compute.

## Decision

Take the smallest tested payload whose unseen byte accuracy is
within 2 percentage points of FP32 or better, whole groups within
5 points or better, and all-group relative squared state error at
most 1.25× FP32. Qualify if this needs at most 128 bytes plus shared
tables, otherwise record a negative. Compare with storing the
original eight bytes. Exact source states also depend on history.
This cannot establish low-bit learning or a shared vocabulary.
