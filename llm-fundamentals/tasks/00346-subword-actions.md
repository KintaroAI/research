# F358 · Do action and property words also form branches?

[F353](../00353-subword-placement/README.md) found a coherent
hierarchy in the projected search keys of 64 nouns after averaging
768 matched contexts. Test two new vocabularies and ask what remains
in an **individual** natural occurrence. No training or closed exam.

## Lock the vocabularies

These words are new evaluation markers. They are all single IDs with a
leading space in F257 and have training exposure. Record their
frequencies and require separation from the previous noun panels.
No claim of new words learned from examples. People supply the
categories and select examples. Supply no word tags, categories or
desired number of groups to the frozen encoder or clustering algorithm.

| Past-tense verbs | Words |
|---|---|
| Movement | walked, ran, jumped, climbed, hopped, crawled, flew, swam |
| Speech | asked, told, answered, whispered, shouted, replied, yelled, exclaimed |
| Thinking | thought, knew, remembered, forgot, decided, understood, realized, wondered |
| Perception | saw, heard, watched, looked, listened, smelled, tasted, touched |
| Social support and contact | helped, hugged, kissed, thanked, shared, gave, waved, saved |
| Object handling | pushed, pulled, picked, lifted, dropped, held, grabbed, carried |
| Making and decorating | made, drew, painted, built, wrote, created, decorated, folded |
| Posture and rest | sat, stood, lay, stayed, slept, rested, stopped, waited |

| Adjectives | Words |
|---|---|
| Size | big, small, huge, tiny, large, little, giant, tall |
| Color | red, blue, green, yellow, pink, purple, white, black |
| Emotion | happy, sad, angry, upset, excited, scared, worried, proud |
| Social traits | kind, nice, friendly, gentle, helpful, honest, polite, rude |
| Physical sensation | soft, hard, rough, smooth, wet, dry, hot, cold |
| Flavor and food | yummy, delicious, tasty, sour, juicy, sweet, spicy, bitter |
| Appearance and praise | pretty, beautiful, lovely, cute, wonderful, amazing, great, perfect |
| Bodily state | hungry, thirsty, tired, sleepy, weak, sick, healthy, asleep |

The group assignments are approximate. For example, social contact
overlaps with motion, and an apparent adjective can have other uses.
These are written word forms selected by surface cues. This is no
part-of-speech annotation or test of a unique correct ontology.
A vocabulary and count check on shard 43 preceded the choices.
No model score entered selection.

## Select disjoint contexts

Take 24 natural occurrences per word, half at position 4 and half at
11 of 16 IDs. Use open TinyStories shards 43–45 and exclude canonical
matches to all 47 other shards. No repeated story, source window
or masked context within or between panels. Require ASCII text,
intact word boundaries, exact token round trips and just one tested
word from that panel. Exclude its neutral word. For verbs require a
preceding pronoun or one of and, then, also, just. For adjectives use
a determiner, copula, degree word or one of felt, got, seemed, looked.
Exclude “kind of”. These cues reduce ambiguity without resolving it.
Use seeded selection independent of the encoder. If there are too few
candidates in a required cell, stop.

Replace the marker by “did” or “good” respectively for context controls.
Take the first six selected contexts per position per word (768 total
per panel) as shared donor frames. Substitute every test word at the
marker, including each donor's own word. The resulting 49,152 inputs
per panel may sound odd. Require exact 16-ID exclusions across the
F257 training stream and the altered F314 Eight and F327/F332 blocks.
Resample any source whose natural, neutral or donor variants overlap
training before any new embeddings are scored. Check the natural and
masked cases against earlier group panels as well. Retain the hashes,
source locations, selection history and per-word exposure counts.

## Measurements

For each panel separately, split each category into two sets of four
with a fixed random seed. Compare the same frozen Paired, Copy and
Unpaired models as F353. Build F350 average-linkage trees on centered,
unit-length profiles without using any category assignment. Average
before centering. Measure purity over the 224 same-category pairs and
5,000 permutations within bank. Also give the cross-bank comparison
using each word's closest other-bank partner out of 32 (chance 12.5%).
Resolve ties fractionally.

* **Matched** averages all 768 shared donor frames for each word.
  Compare stored 16-ID messages and search projections.
* **Natural** averages the 24 real occurrences. **Context** averages
  the same 24 with the marker replaced by its neutral word.
* Include each model's input table rows, a character-bigram spelling
  baseline, and F351 binary bags of the natural and neutral passages.
* **Single occurrence** compares one independently sampled passage
  per word across two banks. Repeat 24 times with distinct real
  passages, holding marker position fixed within each round. No
  averaging by word before the search. Score both natural and neutral
  views. Also check the per-example difference, full vector minus
  neutral vector. This extra read requires knowing the marker position.
  Report the mean nearest-partner accuracy, each position and a
  within-bank permutation check with labels shuffled consistently
  across all rounds. Include natural and neutral single-passage bags.
  These are diagnostic comparisons. Single-passage search still uses
  a curated set of words and known positions for scoring.

## Decision and qualification

Keep F353's matched Paired key requirements on **each** panel. Require
purity at least 0.35 and above the 99th percentile of the null, at
least 0.10 above both Copy and Unpaired, at least 37.5% nearest accuracy
with at least 25% each way and six categories above chance. Require
95% intact natural and edited passages from the same model. Repeat
the same tests on the stored message separately. The primary result
passes only if the matched key passes on both vocabularies. Any point
miss is negative. Percentile alone missing is inconclusive. Show both
panels even if only one passes.

Verify input hashes, exposure and exclusion checks, individual
substitutions and bank balance. Reproduce F353's primary noun reference
and check F350/F351 scoring, synthetic known and damaged cases,
ties, single-episode grouping and verdict boundaries. Stop scoring
if qualification fails. Fewer than 32 distinct profiles in a scored
averaged model view, nonfinite data or a mismatch is inconclusive.
Save messages, keys and reads, replay, independently reconstruct the
measures on CPU and check the source records and exclusions.
Use at most eight CPU threads or workers, 12 GB host RAM and the
3090 for brief frozen inference, capped at 10% of GPU memory.
Limit commands to 3,600 seconds and the study to 120 minutes.
