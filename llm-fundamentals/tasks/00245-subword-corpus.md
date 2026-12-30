# F257 · Is the subword stream an exact replacement for the open text?

Changing tokenization can move a cue into the recent window or
silently change the spelling. Keep the [F146](../00146-story-depth/README.md)
training, validation and report streams byte identical, including
their final partial stories. Do not use the closed exam.

## Procedure

Fit a 10,000-entry byte-level BPE tokenizer on a prefix of 16 MiB
of the training split, cutting back to a paragraph boundary. Include
all 256 bytes. Use Hugging Face tokenizers 0.22.2 with ByteLevel
pre-tokenization, regex splitting and no added prefix space, special
tokens or normalization. Hold IDs 10,000 and 10,001 for later queries
and 10,002 through 14,097 for internal symbols. They cannot occur in
the corpus. Encode each split in deterministic blocks ending at blank
lines where possible. Keep all bytes and record block offsets. Store
little-endian unsigned 16-bit IDs and a byte string for each ID.

Before the main conversion, bind F146 file hashes and the tokenizer
implementation, verify two fits match, round-trip case, spacing,
unseen Unicode and excerpts from each stream, reject altered bytes
and make sure corruption and reserved IDs are detectable. Check ID to
byte conversion independently of the tokenizer decoder.

## Decision

Require all bytes of all splits to round-trip, every ID to be in
range and the saved tokenizer to reproduce the pilot. Require at least
two source bytes per token separately on training, validation and
report. Two is the break-even rate for the uint16 storage used here.
Report bytes per token, token frequencies, unused rows and payload
sizes before and after conversion. Keep tokenizer costs distinct.
A full independent pass must reconstruct the source hashes from the
saved IDs without needing the tokenizer library. Verify a fresh
encoding of fixed blocks with the saved tokenizer. Missing data,
nondeterministic vocabulary, setup failure or failed integrity check
is a blocker. A qualified conversion below the storage criterion is
a negative result. No language model training or inference here.
