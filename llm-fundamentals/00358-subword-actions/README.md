# F358 · Word groups extend to verbs and adjectives

**Positive for the projected search key on both panels. Negative for the stored message.**

[Plan](../tasks/00346-subword-actions.md) · [Requirements](../tasks/00346-subword-actions.json)
· [Passages](../dev/action_panel.py) · [Experiment](../dev/subword_actions.py)
· [Measurements](../dev/action_probe.py) · [Tests](../dev/test_subword_actions.py)
· [CPU audit](../dev/audit358.py) · [Results](/home/user/data/research/llm-fundamentals/exp_00358/001_actions/verified.json)

Given the same surrounding text for every word, Paired found a
word from the same group for **30 of 64 verbs** and **45 of 64
adjectives**. The frozen model had learned to match neighboring
passages without word-category labels. It knew these words already.

With just one natural passage per word the same search found the
group only 23.1% and 20.7% of the time. **Subtracting a second
reading with the word hidden raised those scores to 37.3% and
47.3%.** That costs a second pass and requires locating the word.
The word's input embedding alone still did better on both.

## Hold the surroundings fixed

Compare three frozen [F332](../00332-subword-align/README.md)
models. Copy learned reconstruction. Paired also learned which
16-subword passages were neighbors. Unpaired used the same objective
with one side displaced by a block. Read their 512-coordinate FP16
messages and the 128-coordinate FP16 keys derived from those messages.
Only the messages supply the decoder.

Use 64 words per panel, with eight words in each of eight human
categories. Randomly assign four words from each category to
each of two banks. Average each word's vectors, center across the
64 words and normalize. Compute cosine similarity and merge by
average linkage without category labels. For each of 224 pairs
from the same category, find the smallest branch containing both.
Purity averages the fraction of that branch from their category.
Separately choose each word's nearest neighbor among 32 other-bank
words. Chance accuracy is 12.5%. Ties get fractional credit.

* **Matched** puts every word into the same 768 passages, 384 at
  each of two positions. Some substitutions sound unnatural.
* **Natural** uses 24 distinct real passages per word. **Context**
  replaces the word with “did” for verbs or “good” for adjectives
  in these same passages.
* **Table** uses the model's input embedding for each word alone.

Each cell gives hierarchy purity and nearest-word accuracy.

| Panel | Model | Table | Matched message | Matched key | Natural key | Context key |
|---|---|---:|---:|---:|---:|---:|
| Verbs | Copy | .354 / 54.7% | .183 / 21.9% | .192 / 20.3% | .271 / 26.6% | .273 / 34.4% |
| Verbs | Unpaired | .358 / 56.2% | .177 / 21.9% | .195 / 25.0% | .209 / 26.6% | .258 / 28.1% |
| Verbs | Paired | .346 / 59.4% | .192 / 28.1% | **.362 / 46.9%** | .473 / 59.4% | .406 / 59.4% |
| Adjectives | Copy | .313 / 57.8% | .192 / 21.9% | .196 / 18.8% | .266 / 29.7% | .317 / 29.7% |
| Adjectives | Unpaired | .311 / 57.8% | .192 / 23.4% | .196 / 18.8% | .301 / 31.2% | .304 / 25.0% |
| Adjectives | Paired | .336 / 54.7% | .215 / 35.9% | **.553 / 70.3%** | .564 / 65.6% | .408 / 60.9% |

Both matched Paired keys cleared .35 purity, the 99th percentile of
5,000 permutations within the two banks (.219 and .220) and the
required .10 margin over both controls.
The margins over the stronger control were .167 and .357.
Both beat 37.5% nearest accuracy and 25% each way (50.0% and 43.8%
for verbs, 68.8% and 71.9% for adjectives). Seven verb categories and
all eight adjective categories beat chance, above the required six.
Speech was at chance. For example, “told” found “listened” across a
category boundary. “Ran” found “walked” and “tasty” found “juicy”.

The matched messages missed the purity, control and nearest
requirements on both panels. Paired restored all 3,072 natural
passages and 98,301 of 98,304 matched inputs exactly. That set
includes each donor with its original word. Copy and Unpaired
each missed one matched input and no natural passages. All three
passed the 95% recovery floor.

Character-bigram spelling alone gave .189 / 20.3% for verbs and
.214 / 11.7% for adjectives. Binary token bags in natural passages
gave .393 / 51.6% and .567 / 67.2%. With the marker hidden, bags
still gave .393 / 53.1% and .509 / 67.2%. A natural passage often
reveals the category through surrounding words. Comparing words
in identical contexts removes that shortcut.

## Use one occurrence at a time

Choose one fresh passage per word in each of 24 rounds. Center
within a round and compare to the other bank. **Change** subtracts
the Context vector from the Natural vector for that occurrence
before centering. The two reads isolate some of the word's influence
on the passage. On the Paired key this raised correct matches from
355 to 573 of 1,536 verb searches and from 318 to 726 adjective
searches. The groups still use manually selected words.
The next useful control is to test where context changes the
meaning of a single spelling. On that task a table lookup alone
cannot distinguish uses.

Rates in percent give the overall mean and then positions 4 and 11.
Q99 is the 99th percentile of the mean over 5,000 category
permutations within each bank. A permutation stays fixed over
all rounds. Repeated words make the rounds dependent. The
single-occurrence measures are diagnostic.

| Representation | View | Verbs, all / 4 / 11 | Q99 | Adjectives, all / 4 / 11 | Q99 |
|---|---|---:|---:|---:|---:|
| Copy message | Natural | 17.7 / 17.6 / 17.8 | 15.2 | 19.1 / 19.7 / 18.5 | 15.4 |
| Copy message | Context | 17.3 / 17.8 / 16.8 | 15.0 | 17.1 / 17.3 / 16.8 | 15.0 |
| Copy message | Change | 19.8 / 20.7 / 18.9 | 23.9 | 19.8 / 19.9 / 19.7 | 23.8 |
| Copy key | Natural | 15.2 / 15.0 / 15.4 | 15.1 | 19.5 / 18.6 / 20.4 | 15.6 |
| Copy key | Context | 13.7 / 14.8 / 12.6 | 15.0 | 16.1 / 16.3 / 16.0 | 15.1 |
| Copy key | Change | 19.7 / 19.5 / 19.8 | 22.7 | 20.2 / 22.0 / 18.5 | 22.5 |
| Unpaired message | Natural | 17.4 / 17.3 / 17.4 | 15.2 | 19.0 / 19.4 / 18.6 | 15.4 |
| Unpaired message | Context | 17.5 / 18.0 / 17.1 | 14.9 | 17.2 / 17.3 / 17.1 | 15.0 |
| Unpaired message | Change | 19.7 / 20.7 / 18.6 | 23.8 | 20.1 / 20.7 / 19.5 | 23.8 |
| Unpaired key | Natural | 13.9 / 14.3 / 13.5 | 15.1 | 18.6 / 16.7 / 20.4 | 15.2 |
| Unpaired key | Context | 15.2 / 15.6 / 14.7 | 15.0 | 15.7 / 14.2 / 17.2 | 14.9 |
| Unpaired key | Change | 22.3 / 20.4 / 24.1 | 23.1 | 17.3 / 18.0 / 16.7 | 22.8 |
| Paired message | Natural | 18.9 / 19.1 / 18.6 | 15.3 | 21.0 / 22.0 / 19.9 | 15.4 |
| Paired message | Context | 18.1 / 18.0 / 18.2 | 15.0 | 18.6 / 19.8 / 17.4 | 14.9 |
| Paired message | Change | 26.2 / 27.2 / 25.3 | 23.3 | 30.7 / 29.6 / 31.8 | 23.4 |
| Paired key | Natural | 23.1 / 22.3 / 24.0 | 15.4 | 20.7 / 22.5 / 18.9 | 15.2 |
| Paired key | Context | 19.1 / 18.8 / 19.5 | 15.1 | 16.7 / 16.5 / 16.9 | 15.0 |
| Paired key | Change | 37.3 / 37.0 / 37.6 | 21.2 | 47.3 / 47.9 / 46.6 | 21.5 |
| Lexical bag | Natural | 21.5 / 20.4 / 22.5 | 15.0 | 18.0 / 19.4 / 16.6 | 15.1 |
| Lexical bag | Context | 21.5 / 20.6 / 22.4 | 15.1 | 17.7 / 19.1 / 16.3 | 15.1 |

## Scope and verification

All 128 marker words are **familiar to the models**. Each is a
single subword with a leading space and differs from the earlier
noun lists. In [F257](../00257-subword-corpus/README.md)'s training
stream the least frequent selected verb ID occurs 3,160 times and
the least frequent adjective ID 13,993 times. All 128 also occur in the
altered reconstruction examples from F314 and F327/F332. The new
part here is the evaluation vocabulary and its held-out passages.

This is one training seed in one domain.
The [plan](../tasks/00346-subword-actions.md) lists all words,
human categories and selection cues. A count check in shard 43
preceded selection. From 300,000 TinyStories documents in open
shards 43–45 we collected 126,112 candidate windows, with up to
512 per word and position. We excluded identical canonical documents
from the 47 other shards. Rejecting the same 15 surrounding IDs with
any tested word or neutral in training removed 5,568 candidates.
The 3,072 selected passages come from unique documents, with no
repeated frames after hiding the marker. The groups are rough.
A word can have multiple uses. Surface cues give no guarantee that
every occurrence has the intended part of speech or sense.

Preparation first caught a mismatch in the altered F314 word counts.
The update log indexes training draws. Recreating the original
corpus offsets reproduced both the saved input digest and histogram.
A trial cap of 64 candidates per cell left only six usable examples
for one position of “little”. We increased the cap before scoring
and kept the exclusions and the required 12 examples per position.
The first preflight stopped at F326's three-thread requirement.
After matching the reference thread count, the earlier scoring
controls and the original [F353](../00353-subword-placement/README.md)
Paired noun vectors and reads reproduced. Eight unit tests passed.
Full replay matched the saved arrays and score file exactly. The separate CPU audit
reopened every source story and searched the training sequences.
It checked the table rows and key projections from the model
weights, reassembled all edits and recounted the 48 hierarchies
and 40 single-occurrence comparisons.

Use source `e7f15ad9` with the [Makefile](Makefile), archived input
dependencies and the TinyStories shards. Run on the 3090 capped
at 10% device memory for frozen inference. No new training and
no closed exam. Outputs and logs are under
`~/data/research/llm-fundamentals/exp_00358/`.

```sh
export OUT=$(mktemp -d)
make test prepare preflight
# Check setup.json against the plan and admit before scoring.
make run verify
cmp "$OUT/scores.json" "$OUT/verified.json"
```
