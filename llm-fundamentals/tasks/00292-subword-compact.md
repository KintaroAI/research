# F304 · Can 96 bytes support search and detail together?

[F280](../00280-subword-trits/README.md) restored 85.45% of subwords
from a 96-byte Hybrid root, with just six exact passages in 2,048.
[F283](../00283-subword-bridge/README.md) reached 59.67% matched
rival accuracy by fitting a search projection on the frozen 1,024-byte
F263 Mean root. [F286](../00286-subword-keyrate/README.md)'s small
keys still needed a separate detail source. Can one Hybrid packet
at an address serve both purposes?

## Freeze the entire encoder and decoder

Use the terminal F280 Hybrid writer independently on every passage
and query. Encode eight-ID leaves and merge in FP16, three times for
64 IDs or once for 16. At the final node serialize the actual Hybrid
fields, alternating one sign bit and a two-bit level. Keep exactly
96 bytes. Erase the source and all intermediate activations before
opening. Projection and decoder independently consume the same
unpacked values derived solely from these bytes. Open by predicting
children from that node down to greedy IDs. Never pass in the
projected key, original words, other text or true children.

The 64-ID record is smaller than the 112-byte 14-bit original. At
16 IDs the original is only 28 bytes. F280 trained its hard channel
at **64** IDs. Using that channel at 16 tests a different height.
Record validation fidelity at both lengths before fitting. Separately
show the 16-ID reader on the original F280 FP16 messages. Also score
the fitted Synopsis map on F278 with just the query restored to FP16
and its own validation center, keeping compact passage packets.
That intervention may expose query damage. It cannot rescue the
primary outcome.

## Three small search maps

Repeat the [F283 fits](../tasks/00271-subword-bridge.md) on messages
recovered from the actual bytes. **Synopsis** matches 64 story IDs
to the first 16 synopsis IDs. **Next** uses the following 16 story
IDs. **Shift** rotates each batch of synopses by one, keeping a
stable incorrect partner. Include centered **Raw** Hybrid cosine.
All fields are compressed independently, even for the shifted fit.

Keep [F281](../00281-subword-matched/README.md)'s first 16 groups
of 256 out of fitting. Use the same 262,144 remaining rows, fixed
negatives, F283 eight permutations, seed 2831, 8,192 steps. A
512→512→512 FP32 GELU map per fit is shared across both sides.
Use the original input scaling, slot normalization and FP16 rounding,
symmetric 256-way contrast at temperature 0.10, AdamW at 0.001 and
norm clip one. Evaluate on both reserved views at 0, 256, 1,024,
2,048, 4,096 and 8,192. Use the terminal weights only. Only the
projection learns. No end-to-end update or exposure to evaluation
galleries. The Next data still use synopsis-based selection.

## Opening the selected story

Use [F278](../00278-subword-expanded/README.md)'s 128 hard and 512
random episodes. Compute FP64 cosine after subtracting each field's
own validation mean on F283's original calibration IDs. Preserve both
directions and split ties within 1e−9. Show hard matched rivals,
four-way choices and the overlapping exact-word subset. Show
uncentered and rotated choices. Compare directly against the
archived F283 Mean fits, their raw root and character trigrams.
F280 also had extra training. Differences from F283 combine the
checkpoint and interface changes.

Let w be the vote mass on the true destination and a the fraction
of its original IDs returned from that destination's saved packet.
Report address, direct ID, eight-ID leaf and full-text recovery.
Measure **joint ID recovery** as mean w × a over all decisions.
Each wrong address gets zero. Its paired gain over uniform is
mean (w − 1/m) × a with m eligible choices. Also count correct
address with exact full text, token agreement of all selected
outputs including wrong addresses, and donor accuracy from rolling
the destination packets by half the field. Keep the two directions
separate. The forward text target has 64 IDs and the reverse has
16. Count all failures, even when a whole passage is rarely exact.

**Primary is Hybrid Synopsis on hard rivals.** Require all three.

1. Mean accuracy at least 55%, 95% lower bound above 50%, both
   directions above 50%, positive paired lower bounds over Raw
   Hybrid and Shift. Require summed variance at least 0.001 and
   most frequent share at most 5% on both root and key fields.
2. At least 80% of hard 64-ID passage subwords restored directly
   with a lead of at least 30 points over donor, following the
   [F298 screen](../tasks/00286-subword-edges.md).
3. A positive paired lower bound on forward joint ID gain over
   uniform. Also compare joint ID recovery to F283 Synopsis.

Use 5,000 paired whole-episode draws, seed 2751. This is a usefulness
screen. The 55% floor asks for at least half of F283's lift above
chance. Claim retention of F283 matching only with a paired lower
bound above −5 points versus F283 Synopsis. Keep F283's stricter
absolute test separately, above 60% and a positive lower bound
over character trigrams and F263 Mean raw. Show every gate on failure.

## Transfer to related words

Apply every terminal map unchanged to [F290](../00290-subword-neighbors/README.md)'s
336 natural 16-ID snippets and interventions. Use the 16-ID validation
center on both sides. Test the same 42 four-way galleries, the
first 20 separately, both orientations and directions, and eligible
pooled neighbors. Include neutral, scrambled and fixed contexts,
the other original edits and the lexical references. Compare the
F283 frozen Mean maps recorded in F290 as FixedNext, FixedSynopsis
and FixedShift. The larger F290 Next and Synopsis headline results
used different, adapted writers.

Next is the designated secondary animal test. Use the F290 gates
of at least 40%, lower bound above 25%, both directions, orientations
and pooled top-five precision above 25%, the same spread limits
and positive paired bounds versus Hybrid Shift, neutral, F263 Mean
and trigrams. Also require positive lower bounds over uniform on
correct address with the original destination animal ID recovered
at its actual position. Show joint exact 16-ID return, direct marker
and other-ID recovery separately. Use 5,000 whole-gallery resamples
stratified by orientation, seed 2901. Marker positions and families
enter evaluation only. This tests four familiar pairs with repeated
probes. It cannot establish general meaning or a new vocabulary.

## Budget and verification

Recompute the 1,024-byte projected key on demand. Caching it brings
a record to 1,120 bytes. Count projection parameters separately.
This is a small exhaustive search. No speed claim. Leave F298's
all-edge training as a separate comparison. Keep the closed exam sealed.

Use the 4090 or 3090, BF16 Flash and 32-row writer batches. Bind
all sources. Require F280 report packet and greedy-ID replay,
bitwise on its 4090 or at least 99% bit agreement and 99% ID
agreement on a 3090. Always require exact same-card repeatability.
Check independent unpacking, field isolation, source erasure, donor
delivery, recovered F283 and F290 rankings, score controls, schedule
and optimizer behavior on fresh disposable maps. Weak 16-ID recovery
remains a measurement. Stop for any failed dependency, nonfinite
value, replay mismatch or command over 35 minutes. Save physical
packets, keys, reads, calibration, training hashes, weights, scores
and decisions. Regenerate caches and readouts in a fresh process.
Independently recount addresses, joint scores, controls, paired
intervals and decisions on CPU.
