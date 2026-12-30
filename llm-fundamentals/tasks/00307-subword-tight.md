# F319 · Does a stronger reader improve the 96-byte discrete root?

The [F314](../00314-subword-dose/README.md) Eight model reached
99.68% validation token accuracy after learning to copy arbitrary
substitutions. The 96-byte [F291](../00291-subword-dictionary/README.md)
Learned root missed 90% on the open report. Repeat that fit with
only the initial tree changed. This is an adaptive follow-up on
the same 2,048 report passages. No closed exam.

## Design

Start at the terminal Eight checkpoint, chosen after seeing
its validation curve. Require a verified F314 archive and a
completed 30k run, with at least 99% agreement on original root
readback across cards. Reproduce the F291 Learned terminal packet
bytes and outputs on the same 3090. Use its original policy, 64
12-bit IDs, 32 groups with 4,096 rows shared between slots,
identity gradient to the tree and decoder gradients to the dictionary.
All inner levels stay FP16. All weights can change. Use the identical
F270 sequence of 40k clean batches, 32 rows at a time, seed 2701,
learning rates and optimizer. The extra vocabulary practice is
during initialization only. Use the same validation times and
terminal model, with no checkpoint choice. Re-evaluate before
training with the same hard root and report both unconstrained
FP16 and discrete readings. No retained children or other side input.

## Test

Compare token recovery to the 86.06% F291 Learned result on the
same rows. Require a positive paired lower bound, at least 90%
token recovery, at least a 30-point advantage over a shuffled
packet and no constant fields. Also compare exact passages and
token recovery before training. Use F270's 5,000 paired passage
draws. Count complete passages, exact eight-ID groups, donor and
slot damage, bits per ID, unique records, field entropy and
dominant frequency. Do not count a new bit rate for a change of
initialization. A packet is 96 bytes plus the common model.
These results cannot separate the effects of initial accuracy,
training distribution and the learned representation itself.

Require verified dependencies, same training inputs and starts,
fresh optimizer, dictionary endpoints, ties, source erasure,
slot interventions, gradients and zero-rate controls. Save full
checkpoints, logs, packet bytes, costs and predictions. Require
same-device terminal replay, including every token choice, and
independent CPU verification of the fields, metrics, decisions
and paired effects. Stop on disagreement, nonfinite outputs or
any command exceeding 60 minutes.
