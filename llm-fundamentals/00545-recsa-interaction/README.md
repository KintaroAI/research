# F545 · A trained comparison can learn how the candidates were chosen

**Primary and transfer negative** · [Plan](../tasks/00533-recsa-interaction.md) ·
[Checks](../tasks/00533-recsa-interaction.json)

Combine moved the correct passage into the first two slots **33
fewer times** on the content tree and **1,048 fewer** after literal
search. Two simple controls worked much better. On the tree, ranking
with normalized directions alone raised correct first choices from
745 to 907. A model trained only on exact word interactions reached 943.

## The same 16 candidates

Each query has one source in one of the two banks. Both banks were
scored for all 3,072 stories. The table counts correct addresses
when the source exists. We never insert a missing answer in this test.

| Search | Final ranking | First | First two | First eight | Available in 16 |
|---|---|---:|---:|---:|---:|
| Fold | Original sum | 745 | 977 | 1,314 | 1,487 |
| Fold | Cosine | 907 | 1,107 | 1,384 | 1,487 |
| Fold | Overlap | 828 | 1,057 | 1,404 | 1,487 |
| Fold | Signal | 443 | 602 | 997 | 1,487 |
| Fold | Words | 943 | 1,136 | 1,420 | 1,487 |
| Fold | Combine | 755 | 944 | 1,274 | 1,487 |
| Fold | Exchange | 71 | 140 | 459 | 1,487 |
| Rare | RareKeys | 587 | 1,052 | 1,232 | 1,293 |
| Rare | Cosine | 927 | 1,094 | 1,270 | 1,293 |
| Rare | Overlap | 465 | 623 | 1,015 | 1,293 |
| Rare | Signal | 0 | 2 | 48 | 1,293 |
| Rare | Words | 656 | 822 | 1,117 | 1,293 |
| Rare | Combine | 2 | 4 | 67 | 1,293 |
| Rare | Exchange | 0 | 2 | 27 | 1,293 |

Fold uses the strongest 16 of 192 records reached by F540's
width-64 mean tree. Rare uses F478's first 16 retrieved by term
postings. Its reference promotes the original RareKeys pair then
retains the order of the other 14. Fold ranks the sum of two
unit directions directly. Cosine divides by the length of that
sum. It leaves the candidates unchanged. Overlap adds the squared
rarity of each distinct common ID and adjacent pair.

Signal fits the cosines of the question to the full record
and to its two halves, plus agreement of those halves. Words
fits 16 features about exact subword and adjacent-pair matches.
Combine uses all 20. Exchange retains the correct cosine features
but replaces the question for counting matches. Neither reader
performance nor streaming time was measured here.

## What failed

On Fold, Combine gained 357 and lost 347 first choices relative
to Sum, +10 [−42, 64]. It gained 329 and lost 362 inclusions in
two, −33 [−84, 18]. Its first choices beat Signal by 312
[270, 353] and Exchange by 684 [637, 731], but trailed Overlap
by 73 [33, 112]. Both primary thresholds of 90 failed. On Rare
the first two lost 1,050 and gained two, −1,048 [−1,100, −999].
Intervals use 5,000 paired whole-question draws within shard.

**A clue from the training set.** Each example contained the actual
source inserted beside 15 high-scoring alternatives. In a follow-up
count over the saved training features, the true record had the
*lowest* cosine 17,579 times in 49,152 and the highest only 13,584
times. Average cosine was .581 for the source and .600 for the
others. Validation used a smaller bank of 6,144. There, 1,432
true records were lowest and 2,572 highest, with source and
other averages of .554 and .493. A model can benefit
from favoring unusually low scores under this construction.
The cause of transfer failure needs a matched test with naturally
retrieved sources. The cosine and Words observations are exploratory.

## Work and verification

Constructing the training examples required comparing all 49,152²
and 6,144² pairs offline. The three 32-unit comparators trained
for 3,072 steps each. Combine and Signal selected step 192 on
separate validation data, with losses 1.586 and 2.610. Words
selected step 3,072 at 1.382. At lookup Combine needs up to 16
raw 128-ID records, the two half vectors and the folded vector for
each, plus the original search. A stored normalized vector could
make the cheaper cosine control use the same work as Sum.

Run `make test preflight`, inspect and admit, then `make run verify`
from the [Makefile](Makefile) with a fresh OUT on the RTX 4090.
Two initial setup attempts passed incorrect arguments to the
archived RareKeys function. These stopped before admission.
The corrected call matched both original slots. Verification
recovered all checkpoint statistics and rankings exactly. The
[CPU audit](../dev/audit545.py) reconstructed every held-out
feature and ranking and verified budgets and paired decisions.
Both development suites passed. One seed and reused open stories
limit the inference.
