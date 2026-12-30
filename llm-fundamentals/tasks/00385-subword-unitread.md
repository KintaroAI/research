# F397 · Is a good hidden direction lost to the wrong length?

The frozen [F393](../00393-subword-repairloss/README.md) decoder
read only 102 complete answers under Latent despite .972 cosine
to the true hidden message. A post hoc check of the stored
squared norms found mean slot lengths near 19.3. The original
leaf has unit length. Cosine supervision is insensitive to scale.
Does restoring the length recover the lost answers?

## Change only the readout

Keep the same [F357](../00357-subword-bitdepth/README.md) root,
[F381](../00381-subword-traverse/README.md) routing, [F387](../00387-subword-sidecue/README.md)
Side head and F393 checkpoints. No training. The original stop
rules remain in force. The Latent checkpoint stopped after
4,000 updates. The Text, Wrong and Blend heads received 16,384.
Hold each endpoint fixed and compare it against itself.

Use Unchanged, Text, Wrong, Blend and Latent. First reproduce
the archived reads. Then normalize each 256-component slot of
the reader input to unit length in FP32, round to FP16 and read
through the very same frozen decoder. This changes two scales
per answer. It has no access to the true hidden target. Compare
the raw and normalized lengths and agreement of vector directions.

As a damage control, multiply the Unchanged slots by 19.3 and
round to FP16 before reading. Undo by normalizing the amplified
vectors to unit length, again rounded to FP16. The multiplier is
chosen after F393. It only approximates the strength of the
observed shift and cannot reproduce a different direction.

## Cases and decision

Use the same 512 [F348](../00348-subword-gap/README.md) pilot
and 8,192 report stories. Include all original 65,536 exact
quotes, repeated or otherwise. Keep the closed exam sealed.
First follow the three learned F381 choices with the quote.
Also read at the supplied address. Count correct answer IDs,
complete eight-ID answers, correct address together with the
whole answer, repairs and losses. Report the damage comparison
and whether Blend closes the text gap as secondary diagnostics.

The primary claim is that length alone explains at least half
of the deficit between stopped Latent and Unchanged. For each
of routed answer ID accuracy and routed joint accuracy subtract
the midpoint of the original two rates from normalized Latent.
Require both paired 95% lower bounds above zero. Use 5,000 paired
resamples of complete stories with seed 3971. Report within-head
changes and include the normalized Blend versus normalized Text
comparison even if the primary fails. One selected checkpoint
per objective and an adaptively reused panel limit inference.

## Before and after

Require a verified F393 output. On pilots reproduce greedy
locations and true-address predictions, including the stopped
Latent result. Verify finite nonzero norms, unit lengths within
0.001, mean direction agreement above .99999, and at least 99%
answer ID agreement between the normalized original and the
normalized damage read. These are invariance checks. Do not
require damage to reduce accuracy. Stop on failure, nonfinite
scores or a 900-second read pass. Reopen in a fresh process,
match final answers, then verify counts, changes, interval gates,
magnitudes and cosine calculations independently on CPU.
