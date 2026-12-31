# F567 · Is the selected passage useful on uninterrupted original text?

[F558](../00558-recsa-protected/README.md) and
[F563](../00563-recsa-lookback/README.md) deal with large artificial
interruptions. A useful system should also work on ordinary text,
including the difficult case where missing words have no matching
source. [F564](../00564-recsa-phase/README.md) moves the clock
on the same examples. Transfer its reader unchanged to long,
unmodified sequences. The earlier [F16](../00016-held-out-domain-perplexity/README.md)
tested the risk of changing domains with a different model.

## Two unedited streams

Use the original open F257 report tokens and the repository's
TinyShakespeare input.txt encoded by the frozen F257 tokenizer.
Check exact round-trip of all 1,115,394 Shakespeare bytes to
415,137 token IDs. The F257 report is open development data used
in other studies. F435 and the locator were trained on TinyStories.
Use the plays as a difficult transfer check. Never read the closed
exam. No training or changes in weights or reader priors.

For each stream reserve 32 consecutive pilot windows whose first
predicted positions are 16,384 + 512 × i. Then start reporting at
32,768 and predict each of the next 512 IDs in 2,048 contiguous
windows of TinyStories and 704 of Shakespeare. Use exactly the
previous 15,873 IDs as history, of which the first 15,744 are
indexed. Rebuild the fixed index at each window boundary. It can
include earlier predicted spans once observed. Queries and local
history use the real preceding words. The 512 scored positions
never overlap from one window to the next. Include the initial
letter of every word, punctuation, transitions between stories,
stage directions and repeats. No manual event labels.

## Counterfactuals and work

Compare the same adaptive Local and Local512 to History, Equal
and Always from F564. Score **Displaced** with the same History
call decisions, replacing only the winning prompt's start by
(start + 7,808) mod 15,617 within the same bank. **Adjacent**
uses 128 additional recent subwords instead with the same calls.
Report absolute bits per ID, relative to the two local controls,
harmful 128-ID windows, calls made, largest individual harms and
full cost of rebuilding the index. Also report bits per byte.
Screen exact aligned 128-ID repeats of open training sequences
and report their number. No claim of independent holds on this
reused text. No assumption that a natural next token always
has one correct retrieval address. A remote effect surviving
only against a displaced passage fails the main claim.

Per stream require .001 bits per ID improvement over adaptive
Local and .0005 over both Displaced and Adjacent, with positive
lower endpoints. Separately assess safety against Local512
(.005 maximum cost, including upper confidence endpoint) and
a reduction of 40% in calls relative to Always (including
lower endpoint). Point misses are negative, interval-only
misses inconclusive. Report separately by stream. Use 5,000
paired circular moving-block bootstrap draws of 64 consecutive
512-ID windows, seed 5671 for TinyStories and 5672 for the plays.
Cuts preserve much of the overlap between index histories, but
cannot create new authors or independent plays. Interpret these
intervals as sensitivity to portions of the streams.

## Qualification

Verify original pilot ability to distinguish the supplied source
from a displaced one, reproduce the earlier aligned setup, match
literal search work, offsets and visible-only queries, recreate
all unedited token spans, and require finite costs and agreement
on computed mixture bounds, tie and decision tests. Check the
first 32 natural pilot windows in each stream for correct visible
positions and preserved probability limits. Confirm fresh GPU
replay, independent CPU checks of source slices, sample searches,
prompt hashes, call timing, evidence bounds and decisions. No
wall-clock conclusion from this forecast replay.
