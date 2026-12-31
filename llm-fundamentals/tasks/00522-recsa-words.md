# F534 · Does finding one earlier use help predict a natural word?

[F528](../00528-recsa-openings/README.md) found essentially no gain
from a passage preference on later name introductions. Test whether
training the locator on repeated ordinary words helps an unchanged
reader predict nouns, verbs and adjectives. Avoid invented answers.
A repair means crediting the actual next word after a break.

## Task and lexical controls

Use the existing 64 nouns of [F353](../00353-subword-placement/README.md)
and 64 verbs and 64 adjectives of [F358](../00358-subword-actions/README.md).
Read eight groups of eight per vocabulary in source order. Within
each group sort by descending F257 offsets 10M–15M frequency, stable
on ties. Reserve ranks 2, 3, 6 and 7 for transfer to words excluded
as centers in both directions of this locator training. Mask all
192 words and the F441 name IDs for *every* locator view. The
original language model and earlier name training have seen these
words. They are new as supervised targets in this comparison.

Use open TinyStories shards 39–41. Require exact single-token
whole-word occurrences with a leading space and a suitable preceding
word at both positions, using the noun prefix list and verb and
adjective screens. Exclude adverbial “kind of”. These are lexical
and local context screens, not a full part-of-speech parser.
Before registration a rough CPU spelling and context count on shard
40 found at least 31 possible words in each 32-word half. Qualify
actual support with exact identity, position and tokenization checks.

Use one source story per case and the first and second occurrences
of the same spelling, including case variants when ruling out
earlier mentions. Require 64–224 intervening IDs and a sentence
boundary that preserves all 24 following source tokens and 32 recent
tokens. Hold out the second occurrence. Other stories in the long
context may contain the same word, so count those retrievals
separately. Do not disclose the source position, word or its class
to search or the reader.

Choose by support then seeded sampling, never by any model score.
Select 16 words per class from each half, giving preference to
frequency-ranked random draws with sufficient distinct stories,
seed 5341. Balance target identities exactly.

* For each transfer word use two positive stories for reader
  qualification and eight for reporting. This gives 96 pilot
  stories and 384 reporting stories.
* For each familiar target use four reporting stories, 192 total.
  Require every such target among actual training positives.
* For each transfer word use two additional natural first-mention
  stories for a singleton test, 96 total. Require at least 32
  earlier visible story IDs, with no earlier occurrence in that
  story. Do not repeat positive stories, masked questions or
  training views. Reserve these first mentions for scoring only.

End each visible prefix at 16,382. On repeats insert 3,072–15,360
IDs of unrelated F257 text at the break. Use leads of 0, 4096,
8192 or 12288 as in F528, with all four lengths balanced inside
each reporting word. Draw separate filler windows beginning at
380M, outside training and earlier F520, F522 and F528 regions.
Keep the rest of each original story prefix, including an intact
last 32. For each transfer report story construct an absent-source
control by replacing the whole earlier story before the break with
unrelated text, keeping the exact suffix and the same question.
For singleton cases leave the story intact and place all unrelated
text before it. Neither control guarantees no accidental lexical
matches among unrelated passages.

## Prior support and visibility

Before training, qualify the actual [F516](../00516-recsa-transferage/README.md)
Age4 reader on all 96 reserved stories. Supply the correct aligned
eight-token group at virtual ages 128–121. Compare with Age4
without opening and with a wrong group from the same earlier region
via XOR 64. Require at least .10 bits mean true-target saving
against **each** baseline and positive savings separately in each
class. Require exact replay after changing the hidden final ID.
Stop on failed qualification, any leaked target, any missing cue,
incomplete lexical control or failed score/step check.

Verify the distinct shard and offset sets, target roles, contextual
alignment and masks. Require the same search views when a hidden
target is changed or the true central ID is replaced by another
detected ID. Prove the same query on presence and absence. Verify
no exact masked reporting query or true masked key appears in the
current training or validation rows. Bind earlier F441 and F520
references and reproduce F520 validation. Use open data only.

## Training and search

Continue the frozen-input [F520](../00520-recsa-mining/README.md)
Hard locator from its terminal weights. Keep its architecture,
48-token key without the center, preceding 32-token query, frozen
word table and symmetric objective. Use 65,536 new training pairs
and 4,096 separate validation pairs from F257 training chunks
inside [135M, 295M). Select first-to-second whole-word repeats
64–224 intervening tokens apart, one example per story. Use only
the 96 familiar center words. Prefer rarer targets when selecting
training examples, cap any one word at 10% of training and require
at least 16 positive identities per class. Training need not pass
the grammatical screens. Validation uses different stories.

Two continuations get identical 4,096 steps (eight passes) with
batches of 128, fresh AdamW, weight decay .01, linear warmup of
128 steps to .0001 then cosine decay to .00001, clip norm one.
Use seed 5341. Keep F520's 128 other-view logits plus one extra
competitor in the query-to-key loss. Draw 512 distinct same-style
competitors per batch per style from [330M,350M), with familiar
centers. Match style by whether the earlier 24 positions contain
a paragraph separator. Random takes a uniform competitor. Hard
takes the best frozen starting cosine. Keep the same schedules and
costs. Validate every 1,024 steps and at 512. Stop on nonfinite
results or below 5% among 128 at 512. Use terminal weights.

Scan all eligible occurrences of all 192 single-token lower-case
words at least 512 positions back. Competitor names and spellings
are masked even when scoring a nearby key. No original name-only
preference is used. Compare unchanged F520 (Name), Random, Hard
and TF-IDF cosine over the same masked ID views, estimating IDF
from the current training key documents and ignoring the mask.
Keep every candidate comparison. Count exact positions, original
aligned groups, top eight and accidental same spellings at wrong
addresses. This is an exhaustive diagnostic. No speed claim.

## Live utility and decisions

For each positive story evaluate the actual natural target under
Age4 with no intervention, a supplied address, a displaced address
and each of the four ranked choices. Evaluate Age4 and Hard on the
two negative controls. Use a single temporary read per choice,
not a mixture. Report next-ID cost in bits over the full 10,000
ID vocabulary, first-choice rate and differences by class. Reuse
forecasts for identical contexts and interventions. Keep these
secondary controls and familiar-word results separate from the
transfer tests.

On the 384 held-out-target cases decide three questions separately.

* **Access.** Require Hard to gain at least twelve top-one group
  hits over both Name and TF-IDF with positive lower bounds.
  Also compare with matched Random to isolate mining.
* **Utility.** Require Hard to save at least .10 bits per natural
  target over Age4 with positive lower bound and no negative mean
  saving on any class. Report how much of the oracle benefit remains.
* **Safety.** Require mean extra loss at most .05 bits on each of
  the absent and singleton controls, with upper bounds at most .05.
  Failure concerns automatic reading at these known times only.

For each question a point miss is negative and uncertainty alone
inconclusive. Use 5,000 paired percentile draws of target words
within each class, seed 5342. Keep each selected word's stories
together. Save sources, schedules, mining choices, selected
views, checkpoints, rankings, positions and live scores. Check
fresh inference and checkpoint validation, and independently
audit support, schedules, ranks and decisions on CPU. No claim
of bitwise retraining or unannounced retrieval.
