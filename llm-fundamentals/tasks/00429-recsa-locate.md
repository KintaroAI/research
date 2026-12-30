# F441 · Find a name's group without its address

[F438](../00438-recsa-force/README.md) supplied a location to
the final query. Initial counts suggest it can use the disclosed
group. Can one extra **content lookup** choose a single useful
group for the same chronological tree without a supplied location?
Test on the open F431 interruptions. Use a deliberately
name-specific detector and score all eligible candidates at the
one question. This is an upper budget for a future sparse index.
Repeating this scan at every position would be quadratic.

## A locator trained on self-supervised repetitions

Find capitalized one-token words in F257. Normalize a leading space.
Retain spelling types with over 16 mid-sentence occurrences and
over 10% mid-sentence share in training positions 10M–15M.
Approximate boundaries from the preceding punctuation or newline
and exclude words immediately followed by a letter. An input check
found 226 types and covered the target spellings. The stricter
100 and 50% rule excluded nine of the answer IDs and was rejected.
This is an open development test. Never consult the two candidate
answers, any edit positions, insertion offset or story label to
choose an address.

From training positions after 15M sample one repeated word per
story, using double newlines as boundaries. Require consecutive
mentions of that type separated by 58 to 368 positions. Represent
the earlier position with the 24 tokens on each side, omitting the
central word. Query with the 32 tokens immediately before the second.
Mask every retained name type from both views. The two halves do
not overlap. No archive, test edit or F431 filler enters this fit.
Take the first eligible repetition per story. Use 131,072 rows for
training and the next 4,096 for validation, with distinct stories.

Initialize a two-block width-128 bidirectional encoder using frozen
F258 word embeddings projected down by a learned layer. Share
the trunk. Learn separate positional signals and outputs for
queries and addresses. Fit normalized dot products at temperature
.07 by symmetric in-batch cross entropy on batches of 128. AdamW,
peak rate .0003 with 256-step warmup and cosine decay to 1/10.
Use seed 4411 for 8,192 updates, fresh shuffled order each epoch.
Check validation at initialization and after 512, 2,048 and
8,192 steps. Require better than 5% top-one on 128-way validation
after 2,048. Stop for nonfinite gradients or failure to learn.

## Intervene without supplying the answer

At the answer site only, retrieve among capitalized candidates
at least 512 positions old, with enough surrounding history.
For each match open the chosen eight-token group at that query
in each head and layer as in F438. The existing reader sees the
ordinary words. It receives no new hint about the correct name.
If the set is empty use free ranking. Test identical 128 pairs
in Lead and Gap at 4,096 and 16,384. Check that both versions
produce the exact same locator inputs. Report candidate counts,
top-one and top-eight exact group coverage, exposure and strict
two-edit decisions. False positives in Lead matter.

* **Learned** uses the trained score.
* **Mean** uses cosine of frozen mean F258 text embeddings.
* **Bag** uses cosine of counts weighted by negative log training
  unigram frequency, add one smoothing. Ignore masked positions
  in both controls.
* **Shift** sends Learned's result halfway around the candidate
  list as a wrong-address control.

Keep F438 Score and Exact as unmodified reference and privileged
comparison. Require at least 15 strict Gap wins at 4,096, ten
above Score and Shift with positive lower 95% bounds and at
least 90% of the Score Lead wins. Secondary claim for learning
requires five more wins than **each** static retrieval method
with positive lower bounds. A point miss is negative and a
bound-only miss inconclusive. Report all comparisons at both
lengths with 5,000 paired story draws, seed 4412. No test tuning.

## Checks

Bind the verified archives and compare fixed Score and forced
reader predictions to F438. Check eligibility and exact name
masking before evaluation. Reproduce pilot pair extraction by
a separate walk. Mutate hidden answers and padding. Check cost
and rank conventions, frozen parameters, rates and stopping
criteria. Stop on failed checks, deadline or failed replay.
Recreate all four address lists, validation curves and final
scores from saved checkpoints in a fresh process. Independently
audit eligibility, shortlist sorting, paired answers and
comparisons on CPU.
