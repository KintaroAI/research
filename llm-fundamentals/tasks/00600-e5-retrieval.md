# F612 · A frozen dense retrieval baseline

1 January 2027. Two baseline studies within two hours, through 17:13 UTC.
First qualify a flat reference. Then reuse its actual vectors in the existing
search hierarchy. CPU and one RTX 3090. No training, generation, private
corpora or closed exam. Start from 43214ac4 and F611's open suite.

Will retrieval with pretrained associations reach more complete evidence
than F611's global lexical index? Keep all histories, observation order,
support, k=4 and readout unchanged. For every case send only visible text
and current cue to the system. Use the E5-base-v2 safetensors revision
f52bf8ec8c7124536f0efb74aca902b2995e5bcd with query and passage prefixes,
masked mean pooling and unit length. Encode at most 480 content WordPieces
per passage with 32 overlap so no text is silently dropped. One passage
per short observation. Reject overlong questions. Keep repeated addresses.
Precompute immutable content-only vectors without metadata. Score all visible
chunks by dot product and use a record's best score. Resolve equal scores by
earliest chunk. No fallback. Charge encoding, storage and search separately.

Measure any and all support at four, gains and losses, returned bytes, search
time, vectors and writing work. Compare on the four F611 panels with the same
seeds, sizes and fixed copy reader on MQAR only. Primary evidence is All@4 on
MuSiQue, where the lexical reference solved 307/2417. Seek a positive paired
change, with a 95% paired bootstrap interval above zero before calling a
clear descriptive gain. Report all other subgroups and misses. A tradeoff
between direct and indirect lookup is a valid result. Check NoLiMa fixed at
16 before 256. Rotate questions across unrelated templates as a damaged
control on identical histories. A shortcut can recover a conspicuous sentence.
Require a positive net difference from damaged retrieval at short range
before interpreting a change at long range. Keep the host-line check separate.
Do not infer answer quality, sample independence or a new held-out result.

Before the full run verify six source hashes, all F611 subgroup counts and
controls. Check fp32 agreement of GPU vectors against separately prefixed
texts (cosine at least .999 on the pilot), exact binding, changed facts,
duplicate addresses and causal prefixes. Check an unambiguous literal retrieval
and a record longer than the model window, plus swapped source and blank
controls. Stop for failed inputs, dropped token spans, wrong identity,
incompatible digests or score errors. Preserve negative model results.

After the index is built, measure the common query cost separately.
Use the first eight distinct queries per family or all if fewer, with
one warmup and five single-question timings. Compare singleton results
with saved batch vectors by cosine. Include tokenization and transfer to CPU.
For fixed NoLiMa, rotate by 29 of 58 within size, which changes all
template families. Preserve the actual dataset scores alongside the cue
control. Count index work over all occurrences regardless of deduplication.
