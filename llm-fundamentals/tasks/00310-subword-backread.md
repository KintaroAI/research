# F322 · Does reading one old word extend to the whole message?

[F320](../00320-subword-tworeaders/README.md) read 7,727 of
7,808 old markers with Dual. Test complete eight-ID phrases from
a different archived probe and compare reading in both directions.
No training or additional anchors. Open evidence only.

## Freeze three versions

On the original 3090, load Old ([F259 Mean](../00259-subword-slots/README.md)),
Eight ([F314](../00314-subword-dose/README.md)) and Dual (F320).
At the leaf all versions take eight IDs and serialize two FP16
vectors in 1,024 bytes. Use all 16,384 F259 report rows in their
original order and the **original stored bytes** for old writings.
Cross every writer with all three decoders. Donors rotate the
whole archive by 8,192 messages. Do not provide any text, writer
label, alignment or other information to a decoder. No target
conditioning. Each prediction is a greedy choice over text IDs.

Use [F311](../00311-subword-recheck/README.md)'s verified
membership mask to report the 8,747 rows absent as complete
phrases from F257 training, 7,637 present rows and all rows.
The split tests absence from the unmodified training stream.
Individual words and shorter strings can recur and random
substitutions may create new strings. Compare each result with
the original F259 readback for agreement per ID, whole phrases
repaired and whole phrases damaged. Report token, donor and exact
rates. Reverse readability is a separate question.

## Decision

Primary is Old written, Dual read, on absent phrases. Require
90% exact and a 30-point token advantage over unrelated packets.
Require the paired lower bound on the whole-phrase difference
above −5 points versus Old reading itself and above +50 points
versus Eight reading Old. Resample the absent rows 5,000 times,
paired over readers, seed 3221 with default_rng int32 draws.
These intervals condition on one model family and the selected
windows. Closely spaced phrases may share wider story context.
This is an adaptive follow-up. It cannot establish robustness
across many revisions or subsequent usefulness for prediction.

Require exact reproduction of original wire and intact transcript,
at least 99% cross-device agreement on the 2,048 F263-panel leaf
readbacks of both newer models, a correct F311 partition and known
gates. Check reversal and donor controls, duplicate archives and
source erasure. Serialize every delivered wire and output, rerun
in a fresh process and independently audit identities, choices,
intervals and gates on CPU. Stop on any control failure, nonfinite
value, changed artifact, mismatch or command over 25 minutes.
