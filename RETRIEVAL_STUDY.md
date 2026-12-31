# How can a reader find the right memory and know when to use it?

**30–31 December 2026** · [Previous study](RECSA_STUDY.md) · [Current work](REUSABLE_PREDICTORS.md#where-to-resume)

## Four-hour findings

**Preserve the recent context, then spend extra reads when the
evidence changes.** Which story ended most recently made a larger difference
than changing the lookup rule in our paired test. On the same 768 continuations
the value of retrieving a particular passage rose from .0066 to .0432
bits per subword when we removed nearby clues to that story. Even
with retrieval, the harder forecast cost .418 more bits per subword.
[Compare the paired histories](#the-strongest-comparison-held-the-words-fixed).

[Open the interactive report](/home/user/data/research/2026-12-31-retrieval/index.html)
· [Offline copy](/home/user/data/research/2026-12-31-retrieval/retrieval.zip)
· [Experiment index](/home/user/data/research/2026-12-31-retrieval/experiments.csv)
· [Rebuild and verify](llm-fundamentals/dev/retrieval_browser/README.md)

| Priority | What the evidence supports | Limitation |
|---|---|---|
| 1. Search | Combine a narrower similarity tree with word and pair matches. [F555](llm-fundamentals/00555-recsa-blendlist/README.md), [F571](llm-fundamentals/00571-recsa-pairclue/README.md) | More layouts of the same tree often lost good candidates at selection. |
| 2. Locator | Train on realistic competitors. Let the reader learn from next-token quality. [F523](llm-fundamentals/00523-recsa-minedread/README.md), [F524](llm-fundamentals/00524-recsa-utility/README.md), [F548](llm-fundamentals/00548-recsa-admitted/README.md) | Inserting the answer into the training shortlist created a damaging shortcut. |
| 3. Timing | Local surprise helped after interruptions. Saving credit for eight calls met a strict budget with rare returns. [F584](llm-fundamentals/00584-recsa-transfergate/README.md), [F587](llm-fundamentals/00587-recsa-bucket/README.md) | Frequent interruptions exhausted the reserve. Ordinary uninterrupted stories still favored local prediction. |
| 4. Compression | Keep means for routing. In a compact attention cache keep selected individual keys and values. [F540](llm-fundamentals/00540-recsa-canopy/README.md), [F577](llm-fundamentals/00577-recsa-damped/README.md) | The compact reader still trailed a simpler reader that reopens short prompts. |
| 5. Scale | Rare pairs improved selection at almost the same total time. Selective reads saved real time. [F583](llm-fundamentals/00583-recsa-paircost/README.md), [F585](llm-fundamentals/00585-recsa-changeclock/README.md) | Searching large archives remained expensive. Index construction and local predictions matter. |
| 6. Association | A known link in time helped. Phrase copying and passage reading each contributed. [F538](llm-fundamentals/00538-recsa-chain/README.md), [F572](llm-fundamentals/00572-recsa-vspans/README.md) | Searching again from a guessed intermediate record did worse than direct search. |

Of 71 recorded outcomes, 42 passed their primary check, 26 were
negative and three were inconclusive. The entries include diagnostics,
implementation checks and reused controls. They share datasets, models and sometimes the same
predictions. Intervals describe variation within the stated tests.
We used open development data. The closed exam stayed sealed.
[Raw file checksums](/home/user/data/research/2026-12-31-retrieval/retrieval-raw.SHA256SUMS)
use paths relative to `~/data/research/llm-fundamentals/`.

**Next test.** Preserve links to the start of a story when writing
memory. When a passage wins, compare reading its introduction,
a continuation of the same length or an unrelated passage. Test
supplied and retrieved addresses separately. Charge both reads.
Score the first 32 and full 128 returning tokens, plus ordinary
uninterrupted text. Require gains over using the same budget for
one wider read and over the strong local forecast.

## Starting point

The frozen 16K reader in [F516](llm-fundamentals/00516-recsa-transferage/README.md)
recovered 88 of 384 interrupted name pairs. Its locator found the right
eight-token group 112 times. Exhaustively scoring candidates solved 103
pairs. Supplying the location solved [297](llm-fundamentals/00514-recsa-confirmage/README.md).
Changing the search can help only some failures. The scoring model itself,
the way the reader uses a detail and the decision to consult memory can
each lose a correct answer.

## Original four-hour plan

The study ran from 22:48 Chicago on 30 December to 02:48 on 31 December.
Use open TinyStories and TinyShakespeare data. Preserve the closed evaluation for later.
Reuse of existing panels gives development evidence. In paired tests
change the earlier name, keep the question fixed and require both
edits to favor their respective answers. Check full-vocabulary choices
as well. A known address or the union of several proposals is a diagnostic.

1. **Search.** Compare one wide search with two or four different
   groupings sharing the same budget. Measure which address actually
   wins and how many good candidates the scoring rule discards.
2. **Locator.** Train for better discrimination between competing
   passages. Test transfer beyond names and whether the chosen memories
   help predict the next word.
3. **Timing.** Remove the announced question. Compare reading,
   declining and mixing on ordinary text, missing or misleading
   evidence and distant clues. Include the risk to easy predictions.
4. **Compression.** If time permits, compare learned summaries and
   averaging at the same number of reads.
5. **Scale.** Measure real time, maintenance and storage on the same
   path that delivers the accuracy result.
6. **Association.** Test whether a match can guide a subsequent read
   at equal work. The broader [draft revision idea](LEARNED_SUMMARIES.md#can-a-draft-guide-the-next-memory-search)
   remains deferred.

## What changed in the first comparisons

### Which passages should a reader trust?

[F524](llm-fundamentals/00524-recsa-utility/README.md) trained a
1,601-parameter Transformer to decide how much weight to give
three forecasts. One used only recent text. The others each saw a
different retrieved passage. The model could see how well the two
passages predicted the text already on screen. It assigned initial
weights **before** seeing the next 32 subwords. After each word arrived,
the view that predicted it better gained weight.

On 3,840 different open stories the expected source was in one
bank of 24,576 passages and missing from another. Larger savings
over recent alone are better. No special question about a name
is needed. The moment a story resumes is supplied.

| How the reader chose its initial weights | Source present | Source missing |
|---|---:|---:|
| Previous Soft rule | .018757 | .002437 |
| Train for the correct address | .021660 | .002873 |
| Train for the actual next 32 tokens | .024317 | .004647 |

The last rule assigned the highest score to eight fewer correct
passages than the address-trained network. Yet it predicted the
continuation better. Even a correctly located passage can be
irrelevant to the next few words. The three forecasts also cost
more reader work. Concentrating the older probability on one passage
still saved .023797 bits when the source was present.

### Where an interrupted name was lost

In [F519](llm-fundamentals/00519-recsa-diversity/README.md) one
wide search, two different layouts, and four different layouts each
spent 280 vector comparisons on 128 interrupted stories. Their
final choices solved 24, 23 and 24 pairs. Four searches proposed at
least one successful address in 33 cases. The selector threw away
nine of those opportunities. Simply adding layouts left the main
problem intact.

[F520](llm-fundamentals/00520-recsa-mining/README.md) continued
training the locator. For each query it added one competitor,
either random or the most plausible wrong match in 512 unrelated
mentions. On 384 other stories exhaustive search improved from 132
to 157 correct addresses with the harder competitor. Random training
reached 137. The conventional validation task with only 128 choices
favored random training.

[F523](llm-fundamentals/00523-recsa-minedread/README.md) used those
addresses in the real reader. The full scan kept all 103 previous
successes and gained 24. It preserved 266 of 295 original intact
answers, exactly the required minimum. The cheaper tree rose from
88 to 98. It lost 20 and gained 30, a net change whose interval
included zero. Both tests used the question time.

[F522](llm-fundamentals/00522-recsa-rerank/README.md) improved tree
hits from 126 to 150 by rescoring eight candidates with the question.
Giving just this extra scorer the wrong question still gave 148.
[F526](llm-fundamentals/00526-recsa-keyprior/README.md) obtained 147
by assigning each passage one number before any question arrived.
The original locator always used the real query in these comparisons.
Most correct answers were introduced near paragraph breaks. A
preference for introductions could look like a general memory skill.

### When to ask

[F521](llm-fundamentals/00521-recsa-trigger/README.md) found two
distinct failure modes. Asking only when the original reader
predicted a name with at least 10% probability lost 36 of 88
interrupted preferences. Mixing the retrieved forecast equally on
every question kept 87 of 88, but only 16 of 31 pairs that previously
ranked both answers first against the whole vocabulary.

[F525](llm-fundamentals/00525-recsa-call/README.md) trained a
separate trigger to recognize the 32 tokens preceding a returning
name. With the original locator and a hard switch, this kept 82 of
88 and all 31 full-vocabulary wins. It called on 14.13% of ordinary
prefixes and 94.27% of the name questions. It cannot tell from
those 32 tokens alone whether the answer is already nearby.

## Where the next improvement came from

### Search, encoding and rank

In [F529](llm-fundamentals/00529-recsa-branch/README.md), replacing
the mean at inner nodes by one learned correction moved 41 more
correct addresses into eight finalists at the same beam width.
[F533](llm-fundamentals/00533-recsa-branchread/README.md) repeated
the test on a panel with early and late introductions. The gain
was 25 in the list, four at first place and three in the final
paired answers. Accuracy fell on late introductions. At 49,152
passages [F540](llm-fundamentals/00540-recsa-canopy/README.md)
found 737 first choices with recursive compression and 745 with
the mean at 1,342 comparisons. Keep the cheap mean for now.

A more reliable improvement came **after** finding 16 candidates.
[F547](llm-fundamentals/00547-recsa-unitkey/README.md) normalized
each stored key, improving first choices from 745 to 908 at the
same comparison count. The norms had been influencing the answer.
[F545](llm-fundamentals/00545-recsa-interaction/README.md) added
a trainable comparison of word matches and vector similarity.
Training on 15 hard candidates and inserting the true passage taught
the network an unintended rule. The artificially inserted passage
was often the least similar one. On literal searches the trained
model put **two out of 3,072** correct passages first.

[F548](llm-fundamentals/00548-recsa-admitted/README.md) trained
the same comparator on lists containing a real hit without forced
insertion. That gave 1,023 correct first choices on the literal
search and 1,138 on the tree. [F551](llm-fundamentals/00551-recsa-finalists/README.md)
and [F553](llm-fundamentals/00553-recsa-streamrank/README.md)
asked whether this helps the same frozen reader. On the second
panel of 3,072 different stories, taking two passages among 16
gave these results.

| Search at 49,152 records | Source in 16 | Chosen by cosine | Chosen by trained comparison | Additional bits saved per subword |
|---|---:|---:|---:|---:|
| Similarity tree | 1,346 | 982 | 1,160 | .003181 |
| Literal clues | 1,295 | 1,086 | 1,155 | .001262 |

The last column averages source-present and source-absent readings
equally. Improvement mainly comes from the present case. Missing
sources slightly favored cosine. Over half the correct passages
never enter either individual list. Changing the ranker alone
cannot solve those cases.

### Does another memory lead to the right one?

[F532](llm-fundamentals/00532-recsa-follow/README.md) reached 312
of 384 earlier name groups by following rare word links, but chose
150 against 156 using the question directly at the same budget.
[F538](llm-fundamentals/00538-recsa-chain/README.md) searched for
an event near the question and used the event to find an older
passage. It found 455 older passages against 616 with direct search.
Giving the right intermediate event by hand raised that to 799.
Simply storing the two consecutive parts together reached 778.
This suggests keeping several hypotheses available until new text
can distinguish them. It does not establish a working two-hop rule.

### Cost of reading and writing

[F546](llm-fundamentals/00546-recsa-sharedprice/README.md) halved
reader time by scoring the already visible text in the same causal
pass as its continuation, yet saved only 5.53% overall. The search
code dominated. [F549](llm-fundamentals/00549-recsa-repeatread/README.md)
confirmed predictive improvements with two different searches on a
second panel. The cheaper copying head from [F544](llm-fundamentals/00544-recsa-pointer/README.md)
retained only 40–59% of the original benefit on this panel.

[F550](llm-fundamentals/00550-recsa-fastpost/README.md) implemented
the same word and adjacent pair lookups in C++. On an RTX 4090 with
one CPU thread for lookup, the time through Shared prediction fell
from about 1,290 to 135 ms for 128 questions. All 12,288 ordered
lookups matched. The search structure alone fell from 62.8 to
24.8 MiB per bank, excluding passages, vectors and models. The
whole computation still took over nine times the cost of Recent.
It refreshed a frequency table on each insert batch, a problem
for one-at-a-time writes.

### Is a distant memory useful without a name question?

[F543](llm-fundamentals/00543-recsa-continuous/README.md) searched
on every prediction in a 128-subword ending. A tree using the
frozen locator trained on repeated words retained 90.25% of scan
benefits at 12.81% of the query comparisons. After interruptions
the reader saved .01548 bits per subword and after removing the
real source it still saved .00461. Even the better result recovered
just 3.5% of the penalty for the interruption.

[F554](llm-fundamentals/00554-recsa-reconnect/README.md) tried
a different reader on those histories. Every 32 tokens it reopened
128 tokens around a retrieved address followed by the most recent
32. A separate reader kept the most recent 512 tokens. Their
adaptive combination saved .09405 after interruptions, yet **96
recent tokens alone** saved .13806. An interruption makes much
of the recent history irrelevant.

[F556](llm-fundamentals/00556-recsa-nested/README.md) separated
trust in a passage from trust in the retrieval procedure. The reader
reset its odds on every new passage, carrying the outer odds for
all 128 predictions. That saved .04933 over carrying both sets of
odds. Replacing a 32-token short-context option with a real memory
saved .03893 more after interruptions. Against the standard reader
using 512 tokens it still lost .00595 on intact stories. The next tests used both local baselines on different stories.

## What I would keep

### Spend on different kinds of evidence

Running several layouts of the same tree made little difference.
The better split was between a **similarity tree** and an **index
of rare words and word pairs**. The first can match different
expressions. The second can find a particular combination of
names or objects. The tests measure how often these methods
retrieve the source and improve predictions. We did not assess
semantic understanding.

In [F555](llm-fundamentals/00555-recsa-blendlist/README.md)
we halved each search allowance and alternated the results,
dropping duplicates until we had 16. Of the correct sources
available to either narrower search, 644 were unique to the
tree and 578 to the literal search. Just 418 were available to
both. After rescoring the 16 and opening two, the combined
reader saw the source **1,319 times in 3,072**. The larger
tree alone managed 1,160 and the larger word search 1,155.
The corresponding gains over those two controls were .002797
and .001878 bits per subword. Both indexes still have to exist.

[F561](llm-fundamentals/00561-recsa-doublebank/README.md)
doubled each bank to 98,304 records. Taking the first few
matches of a word biased search toward the oldest records.
Sampling by fixed random priority helped. [F571](llm-fundamentals/00571-recsa-pairclue/README.md)
spent up to half those list visits on rare subword pairs in
either order. Same number of nominees and reader calls.
[F583](llm-fundamentals/00583-recsa-paircost/README.md)
measured each path from visible words through prediction.

| Search in 98,304 records | Source among two opened, of 6,144 | Median ms per 128 queries |
|---|---:|---:|
| Recent text alone | — | 14.83 |
| Tree plus first word matches | 2,117 | 130.40 |
| Tree plus sampled word matches | 2,130 | 130.11 |
| Tree plus sampled matches and pairs | 2,260 | 131.63 |
| Two wider searches | 2,441 | 190.27 |

The pairs earned .001231 [.000655, .001839] bits per subword
over sampling alone. At 8.84 times the cost of Recent, the
full path gained .022533 on average. **4,022 of 6,144** cases
with the source missing got worse despite a favorable mean.
The decision to read deserves its own test. These timings
used a 4090, one CPU thread and prebuilt indexes. No scaling
law follows from two fixed sizes and different question sets.

[F557](llm-fundamentals/00557-recsa-liverank/README.md)
saved 24 MiB per smaller bank by calculating the final 16 pairs
of keys on demand. [F562](llm-fundamentals/00562-recsa-livepost/README.md)
kept ordered lookup and reduced insert cost, though a single
chronological insert still took 91 ms. [F578](llm-fundamentals/00578-recsa-pairstop/README.md)
cut the pair index from 22.28 to 14.40 MB. Its 10.8% speedup
on that lookup became just 0.48% through prediction in F583.
Skipping some second reads in [F576](llm-fundamentals/00576-recsa-secondvalue/README.md)
saved 20.02% of hidden rows while retaining 93.32% of the
gain, short of 95%. [F580](llm-fundamentals/00580-recsa-firstprior/README.md)
shows why turning down the weight on a single passage cannot
fix which completions suffer. For a fixed positive mixture
weight, the sign of the difference from the local probability
depends only on which forecast assigned the answer more probability.

### Keep a strong local prediction available

We used a separate test for continuous access. The reader has about
16K tokens of history and receives the true previous tokens. The
same frozen model prices several prompts. There is no extra training
at a return, and no question flag. This version looks up a single
passage in a similarity tree. **It has never been tested together
with the large two-index archive described above.**

1. Use the last 512 subwords plus short-range phrase votes as the
   default. Start it with 95% of the probability. Give 5% to the
   alternative below. Reset those odds every 512 predictions.
2. The alternative lets 32-, 96- and 512-token prompts compete. A
   separate store looks for literal suffix matches and votes for
   the following token. After each observation, increase the weight
   of forecasts that gave the actual token more probability.
3. Every 32 tokens consider one 128-token passage. Original declines
   if 512 recent tokens have already explained the observed evidence
   at least four bits better than 96. Its evidence resets every 128
   positions. For each admitted call, search 1,024 fixed locations
   using 126 vector comparisons. Present the passage followed by the
   latest 32 tokens. Reset trust in each new passage.
4. A more selective rule waits for evidence that shorter prompts
   are doing better. It also allows an early call after a surprising
   stretch. **Detect** combines 102 statistics of the previous 32
   local prediction costs. **Peak** uses only the largest cost
   under the 512-token model. **Total** uses their sum.

[F534](llm-fundamentals/00534-recsa-words/README.md) trained the
locator to find earlier uses of ordinary words. At a known repeat
of a held-out noun, adjective or verb, the reader put the answer
first 65 times versus 40 in 384 trials. [F552](llm-fundamentals/00552-recsa-grid/README.md)
removed the need for an index of preselected words.
[F558](llm-fundamentals/00558-recsa-protected/README.md)
saved .07115 bits per token over adaptive local prediction at
known ending times. With the end at arbitrary positions on the
clock, [F564](llm-fundamentals/00564-recsa-phase/README.md)
saved .04802. Of 2,048 interrupted stories, 1,915 had a read
overlapping the right passage after return. The median delay among
those hits was **47 tokens**. Contact can mean one token of overlap.

### Is the benefit just copying?

[F572](llm-fundamentals/00572-recsa-vspans/README.md) gave both
sides the same full phrase cache. The passage reader still saved
.04646 bits per subword on interrupted endings. Adding copying
to the reader saved .01305. About 79% of the original reader
gain occurred where that literal cache offered no vote for the
correct token. Other forms of copying remain possible.

On uninterrupted text the conclusion changes.
[F567](llm-fundamentals/00567-recsa-tape/README.md) found
a loss of .000842 against adaptive Local on 1,048,576 consecutive
TinyStories tokens. [F574](llm-fundamentals/00574-recsa-warrant/README.md)
reduced the cost relative to the strong recent anchor to .000036
while preserving 99.2% of the source-specific gain after engineered
interruptions. It still failed to demonstrate passage-specific
savings in uninterrupted stories or plays. On TinyShakespeare,
[F570](llm-fundamentals/00570-recsa-backoff/README.md) traced
83.6% of the phrase benefit beyond frequencies and one-token
transitions to speaker lines. Whole words elsewhere lost probability.
A poor local model and recurring formatting can make a memory system
look much better than it is.

### Why scoring from the first word matters

An especially cheap rule in [F575](llm-fundamentals/00575-recsa-defer/README.md)
cut ordinary calls from 15,525 to 123 and kept 85.1% of the gain
on interrupted endings. We had already seen 32–96 returning tokens
by the time scoring began. When we changed the construction and
started scoring immediately in [F579](llm-fundamentals/00579-recsa-permute/README.md),
it kept just 43.6%. Within F579, the first 32 tokens explained
roughly 78% of the lost passage gain. [F581](llm-fundamentals/00581-recsa-alarm/README.md)
recovered early calls by relaxing a suffix threshold, but overspent.

We then fitted Detect on earlier examples, calibrated all three
triggers on earlier unedited stories and froze them. All retain
the cheap rule's calls. Measure savings over the same reader with
passage reads disabled. Subtract savings with the displaced source
removed. The percentages below measure **how much of Original's
remaining gain we retain**. The call limit in
this table applies to unedited text.

| Scoring starts at return | Jobs | Four | Peak | Total | Detect | Detect share of intact calls | Detect vs both limits |
|---|---:|---:|---:|---:|---:|---:|---|
| [F582](llm-fundamentals/00582-recsa-changeprice/README.md) earlier open test | 1,536 | 43.57% | 82.15% | 80.58% | 82.98% | 19.98% | Uncertain |
| [F584](llm-fundamentals/00584-recsa-transfergate/README.md) different shard | 2,304 | 46.41% | 87.31% | 88.14% | **89.06%** | 20.19% | Passed |
| [F586](llm-fundamentals/00586-recsa-period/README.md) after full stops | 768 | 46.45% | 70.41% | 82.31% | 85.82% | 20.26% | Uncertain |
| [F588](llm-fundamentals/00588-recsa-wholejoin/README.md) missing middle | 1,536 | 13.56% | 58.00% | 70.96% | 74.26% | 24.04% | Failed |
| [F589](llm-fundamentals/00589-recsa-topicjoin/README.md) different story before return | 768 | 101.06% | 107.29% | 109.48% | 108.09% | 24.35% | Uncertain |

The targets were at least 80% of the source-specific gain with at
most 25% of intact calls, including paired confidence limits and
minimum predictive value and safety checks. F582 and F586 missed
the retention lower bound. F589 missed the spending bound. Values
over 100% are possible because declining a bad passage can improve
the final prediction. F584 passed even with the cheaper Peak and
Total controls. Detect cost .000116 more bits per intact token than
the recent anchor there, small but measurable.

### The strongest comparison held the words fixed

In F586, 565 of 768 continuations crossed a story separator.
F588 required all of the source and all 128 returning tokens
to belong to one story. This inadvertently kept some of the
story's opening in the recent context. We turned that into a
paired test. For the first 768 examples, F589 shifted the entire
background earlier by a median of 19 subwords to finish at a
period in another story. The source, target, 4,096-token gap
and lookup clock were identical.

| Recent text ends in | Cost without passage reads | Cost with Detect | Calls on interrupted jobs | Gain attributable to source |
|---|---:|---:|---:|---:|
| The same story | 2.843917 | **2.837347** | 2,034 | .006568 |
| Another story | 3.299385 | **3.255154** | 5,728 | .043154 |

The passage became **6.6 times as valuable**. The paired increase
was .036586 [.033367, .039539] bits per subword. Yet prediction
with retrieval was **.417807 bits worse** [.404007, .431101]. A useful clue nearby
can both improve prediction and reduce the need to look back.
The intervention changed the whole background, so we cannot
assign the difference to one sentence. The two rows reuse the
same targets. The gain column subtracts the missing-source control.

The first practical question for a new mechanism is whether it
improves the absolute forecast when the distant source is useful
but the recent context looks plausible. A trigger based only on
surprise will often decline there.

### A limit on requests, and what it bought in time

The previous intact budget allowed many more calls on interruptions.
[F587](llm-fundamentals/00587-recsa-bucket/README.md)
instead required a hard limit across the **whole** sequence of
jobs. Start empty. Earn a quarter of a call per Original permission.
Save up to eight. When Detect requests a read, spend one if
available. No labels or future permissions enter this decision.
Just the balance carries across 512-token jobs.

| Jobs that include a return | Fraction of all permissions spent | Gain kept with eight saved calls | With one | Every fourth permission |
|---|---:|---:|---:|---:|
| One in sixteen | 21.89% | **86.15%** | 43.24% | 25.25% |
| Every other job | 24.97% | 70.57% | 43.04% | 26.92% |
| Every job | 25.00% | 54.39% | 41.00% | 23.92% |

All three capped policies respected the limit at every step.
Even the uncapped detector spent only 23.15% overall in the
first setting, yet sometimes borrowed against future earnings.
The reserve made bursts possible without that borrowing. At
high frequency there was too little quiet time to refill it.
The last row compares identical totals of 5,431 calls for
saving eight versus reading periodically. The frequencies reuse
the same 2,304 F584 examples. We measured conditional savings on
the returning targets. This leaves intact quality under the cap
and the cost of carrying the balance in live generation open.

[F585](llm-fundamentals/00585-recsa-changeclock/README.md)
timed Detect **without** that cap on a different, smaller sample
of 64 jobs per condition. On a 4090 with a prepared index,
skipping 395 of 489 calls saved **10.01%** on intact text.
On interruptions it saved **4.37%**. Charging one observed index
build per batch would reduce those savings to 3.52% and 1.84%.
Local forecasts and copying dominate. The first audit mistook
allocation time for a remote prediction on an empty batch.
Checking actual rows and repeating the benchmark preserved the
result. The recorded forecasts matched exactly.

### Which details can we compress?

For routing, cheap average summaries were competitive. For reading
details, [F559](llm-fundamentals/00559-recsa-span/README.md)
found a different answer. At the same addresses, exposing 32
individual keys saved .02355 bits per interrupted subword, eight
means .00664 and eight evenly sampled keys .01761.

[F568](llm-fundamentals/00568-recsa-headcache/README.md)
kept the key and value at the largest value norm per group of four
for each head and layer. That saved .03111 but exceeded the intact
loss limit. On different stories, [F577](llm-fundamentals/00577-recsa-damped/README.md)
gave the protected compact reader two thirds of the probability.
It saved .02546 and cost .00016 on intact text. It kept 109.1% of
the protected full reader’s source-specific improvement using
26.89% of the extra cache for reopening. This excludes the search
index and the rest of the model. It still cost 2.89322 bits per
interrupted subword versus 2.67176 for F558's short prompts, with
32 times as many lookups. Use this result for reducing the storage
of an existing long reader.

### What remains open about association?

In [F560](llm-fundamentals/00560-recsa-vote/README.md), voting
with the latest four shortlists helped against a vote over the
current list alone. It still lost .00322 bits per interrupted token
against the original first choice. Combined with the false leads in
F532 and F538, the evidence favors **keeping a direct search
available**. A reliable second hop remains open. The broader
[draft-guided search idea](LEARNED_SUMMARIES.md#can-a-draft-guide-the-next-memory-search)
remains a separate future question.

## Experiments

* [F519](llm-fundamentals/00519-recsa-diversity/README.md) · F519 used 280 scores per question. One, two and four trees solved 24, 23 and 24 interrupted pairs on the same 128 stories. The four-tree selector left nine possible wins unused.

* [F520](llm-fundamentals/00520-recsa-mining/README.md) · Mining a competing mention raised scan hits from 132 to 157 versus 137 after matched random training. Group rose from 112 to 126 with uncertainty.

* [F521](llm-fundamentals/00521-recsa-trigger/README.md) · A .10 probability trigger called on 6.51% of ordinary prefixes, kept 51/88 distant pairs and 13/31 both-first. Equal on all kept 87/88 but just 16/31 both-first.

* [F522](llm-fundamentals/00522-recsa-rerank/README.md) · Hard Group reached 150/384 versus 126 originally and 148 when the correction received a different question.

* [F523](llm-fundamentals/00523-recsa-minedread/README.md) · F523 confirmed all F520 interrupted gains with the actual reader. Hard Scan kept 103 and added 24 wins. It met the intact floor exactly. The updated tree gained 30 and lost 20 against its own baseline.

* [F524](llm-fundamentals/00524-recsa-utility/README.md) · Learning predictive utility saved .02432 bits on present stories versus .01876 for Soft. The matched identity model favored eight more correct passages but predicted worse.

* [F525](llm-fundamentals/00525-recsa-call/README.md) · The learned caller retained 82/88 interrupted answers and 31/31 both-first at 14.13% calls. Displaced calls retained 82 and 27.

* [F526](llm-fundamentals/00526-recsa-keyprior/README.md) · A precomputed key score retained 21 of 24 net reranking gains. A question-free scan still hit 57 groups, warning that story openings may be a shortcut.

* [F527](llm-fundamentals/00527-recsa-assignment/README.md) · Question-specific trust beat fitted constants with one or two old passages. A 43-parameter linear rule retained 96.86% of the three-forecast gain. Two-forecast retention was uncertain.

* [F528](llm-fundamentals/00528-recsa-openings/README.md) · The stored score raised reader wins by 14, all on early introductions. Later hits fell by two, and retrieval missed its registered floor.

* [F529](llm-fundamentals/00529-recsa-branch/README.md) · Changing only parent messages raised shortlist hits from 199 to 240 and first choices from 126 to 143 at essentially the same search cost.

* [F530](llm-fundamentals/00530-recsa-decoy/README.md) · Changing only a copied name made Learned lose 76 correct pairs. A stronger local match blocked all direct copies, cutting this loss to three while giving up four of 82 distant wins.

* [F531](llm-fundamentals/00531-recsa-stream/README.md) · The learned reader beat Soft by .002242 balanced bits on a growing bank, at 1.41% extra time. Sharing exact computations saved 14.12%. A single pass changed 29 decisions.

* [F532](llm-fundamentals/00532-recsa-follow/README.md) · Following the best matches by time or word overlap did not beat a wide tree. Event reached 312/384 groups but selected 150 versus 156 using the question directly.

* [F533](llm-fundamentals/00533-recsa-branchread/README.md) · F533 transferred a +25 [12, 39] shortlist gain. Only nine extra solvable groups reached the beam. Raw first hits changed by +4, reader wins by +3 and later wins by −5.

* [F534](llm-fundamentals/00534-recsa-words/README.md) · The adapted locator found 127/384 earlier groups versus 75 before adaptation. Correct next words rose from 40 to 65. Random competitors found 122 groups.

* [F535](llm-fundamentals/00535-recsa-naturalguard/README.md) · Guard kept 4,176 of 8,426 calls and cut extra bits from .001791 to .000857. Uniform thinning expected .000860. The missing-name cost exceeded .010.

* [F536](llm-fundamentals/00536-recsa-reciprocal/README.md) · Training on groups where each passage answered one question gave 97 wins against 98 raw and 99 on exchanged questions.

* [F537](llm-fundamentals/00537-recsa-selective/README.md) · Checking candidates kept 90.01% of the benefit for 26.58% less time. Missing harms fell from 1,451 to 561. The same gate admitted 96.8% on RareKeys.

* [F538](llm-fundamentals/00538-recsa-chain/README.md) · Keeping consecutive passages together found 778/3,072 older sources. Following a retrieved event found 455 versus 616 directly. Supplying the right event gave 799.

* [F539](llm-fundamentals/00539-recsa-visible/README.md) · Visible words distinguished matching questions. The extra signal cost 3,072 candidate sequences for 384 cases. It improved strict wins by only two [−8, 13] over Key.

* [F540](llm-fundamentals/00540-recsa-canopy/README.md) · Mean found 745 first, Local 734 and Recursive 737 on 3,072 queries at 1,342 comparisons. Full scan found 816. The half-cost test also failed.

* [F541](llm-fundamentals/00541-recsa-floor/README.md) · A .05-bit per-ID floor preserved 64% of F534 savings but only three of the 25 additional correct first choices.

* [F542](llm-fundamentals/00542-recsa-calibration/README.md) · Changing search moved fixed admissions from 54.05% to 96.92%. A past-only median cut RareKeys admissions to 52.64% and halved harms, retaining 67.64% of savings. Cosine kept 79.00%.

* [F543](llm-fundamentals/00543-recsa-continuous/README.md) · Protected retrieval saved .01548 bits/ID on interrupted passages and cost .00065 on intact text. The tree retained 90.25% of scan savings at 12.81% of comparisons.

* [F544](llm-fundamentals/00544-recsa-pointer/README.md) · One pass plus a pointer saved .02312 present and .00633 missing. Counting words saved .00312 and .00086. Most individual continuations still lost probability.

* [F545](llm-fundamentals/00545-recsa-interaction/README.md) · Combining word and key features failed with only 2/3,072 first hits on Rare. On the tree simple cosine found 907 versus 745 for sums.

* [F546](llm-fundamentals/00546-recsa-sharedprice/README.md) · Shared scored visible and future words together. Reader time fell 50.91%, total time 5.53%. Balanced savings rose from .021398 to .021883 bits. Search dominated.

* [F547](llm-fundamentals/00547-recsa-unitkey/README.md) · Unit directions beat sums by 163 first hits and .00333 bits on present questions with unchanged storage and search. Ordered FP16 and FP64 pairs matched in 6,141/6,144 cases.

* [F548](llm-fundamentals/00548-recsa-admitted/README.md) · Found beat cosine by 195 top-two hits on Fold and 63 on Rare. Forcing the target trained the same model to pick from the bottom four cosines on 6,020 of 6,144 Rare searches.

* [F549](llm-fundamentals/00549-recsa-repeatread/README.md) · On 3,072 separate stories Shared beat Three by .000532 bits with RareKeys and .000623 with Even. Pointer kept only 58.61% and 39.85% of Three savings.

* [F550](llm-fundamentals/00550-recsa-fastpost/README.md) · The same 1,755,562 scored candidates and all reader inputs were preserved. Shared took 135.3 and 133.3 ms per 128 questions, still over nine times the prompt alone.

* [F551](llm-fundamentals/00551-recsa-finalists/README.md) · Found improved Shared by .003801 [.002766, .004900] balanced bits on the tree and .001311 [.000554, .002298] with Rare. Pointer improved on both.

* [F552](llm-fundamentals/00552-recsa-grid/README.md) · With 1,024 regular anchors, retrieval needed no candidate dictionary at inference. It saved .01660 bits per subword after interruptions and cost .00055 on intact stories.

* [F553](llm-fundamentals/00553-recsa-streamrank/README.md) · Found improved Shared by .003181 [.002126, .004249] balanced bits over exact cosine on Even and .001262 [.000318, .002298] on RareKeys. Pointer passed on Even and was inconclusive on RareKeys.

* [F554](llm-fundamentals/00554-recsa-reconnect/README.md) · Rereading one neighborhood every 32 subwords with a long-context fallback saved .09405 on interrupted text. Local96 alone saved .13806 versus Local512. Intact safety failed.

* [F555](llm-fundamentals/00555-recsa-blendlist/README.md) · Mix gained .002797 [.001529, .004031] balanced bits over the full tree and .001878 [.000597, .003293] over full lexical search. It uses both indexes, 671 vector scores and 43.96 lexical scans on average before 16 nominee comparisons.

* [F556](llm-fundamentals/00556-recsa-nested/README.md) · Resetting trust on each new passage saved .04933. Retrieval beat a strong short-context control by .03893 but cost .00595 against Local512 intact.

* [F557](llm-fundamentals/00557-recsa-liverank/README.md) · Computing the 16 pairs of half keys on demand saved 24 MiB per bank. Recomputed Found Shared took 4.25% and 4.36% longer than Cached, preserving all 12,288 decisions.

* [F558](llm-fundamentals/00558-recsa-protected/README.md) · On different stories the fixed grid and conservative mixture saved .07115 over adaptive local, .06929 specific to having the earlier passage. Intact cost versus 512 was .00440.

* [F559](llm-fundamentals/00559-recsa-span/README.md) · At fixed retrieved addresses, 32 exact keys saved .02355 bits per interrupted subword, eight means .00664 and eight evenly sampled keys .01761.

* [F560](llm-fundamentals/00560-recsa-vote/README.md) · F560 lost .00322 versus taking the first hit. A trail of earlier lookups helped only against a weaker current-list vote.

* [F561](llm-fundamentals/00561-recsa-doublebank/README.md) · Mix saved .000693 [−.000348, .001735] over full lexical and .004547 [.003490, .005636] over the full tree. Uniform sampling recovered 51 of 92 pair hits lost to posting order and 31.8% of the predictive loss.

* [F562](llm-fundamentals/00562-recsa-livepost/README.md) · Near 49,152 records insert time fell to 1.81% and 1.79% of native eager. Lookup took 100.42% and 100.44%. One chronological insert took 91 ms.

* [F563](llm-fundamentals/00563-recsa-lookback/README.md) · History saved .06939 over adaptive local, skipping 71.47% of intact and 25.51% of overall calls. Missing sources induced the same calls as present.

* [F564](llm-fundamentals/00564-recsa-phase/README.md) · History retained 69.2% savings with unknown return phase. Median first post-return contact came after 47 tokens among 1,915 of 2,048 reached stories.

* [F565](llm-fundamentals/00565-recsa-mixcost/README.md) · Mix retained all F555 decisions and took 12.46% longer than Even, 21.64% less than RareKeys and 31.44% less than Wide. The compiled traversal cut total Mix time by 13.44%.

* [F566](llm-fundamentals/00566-recsa-spread/README.md) · With the same visits, doubling the clues lost 142 reader pairs and .001397 [.000880, .001906] balanced bits. AllFair16 saved .022116 at 108.12 visits versus .021302 at 65.41 for Sample.

* [F567](llm-fundamentals/00567-recsa-tape/README.md) · Retrieval lost .000842 on unedited TinyStories. On Shakespeare it helped over Local but tied displaced reads. The model itself is weak on the plays.

* [F568](llm-fundamentals/00568-recsa-headcache/README.md) · Selecting by value norm saved .03111 bits per interrupted subword vs .02355 for all 32 and .01624 for shifted offsets. The .00115 intact cost exceeded the .001 target.

* [F569](llm-fundamentals/00569-recsa-echo/README.md) · Longer continuation memory lost .00165 on uninterrupted stories but gained .60966 on the plays. Compare to simpler frequency and single-token controls before interpreting.

* [F570](llm-fundamentals/00570-recsa-backoff/README.md) · In the plays 83.6% of additional phrase savings came from speaker lines. The votes lost .08973 bits per whole-word ID elsewhere.

* [F571](llm-fundamentals/00571-recsa-pairclue/README.md) · At 98,304 records Half gained 130 [91, 167] correct pairs and .001231 [.000655, .001839] balanced bits over Sample. It used 65.41 posting visits, plus 120 pair requests and 996 column comparisons.

* [F572](llm-fundamentals/00572-recsa-vspans/README.md) · The passage reader saved .04646 beyond copying and copying added .01305 to the reader. 79% of the original reader gain occurred without a correct literal vote.

* [F573](llm-fundamentals/00573-recsa-selectread/README.md) · Giving half a batch a second read kept 90.14% of Mix savings versus 89.89% expected at random. Gap kept 88.43%. Both missed the 95% and harm targets.

* [F574](llm-fundamentals/00574-recsa-warrant/README.md) · Starting with 95% recent memory kept 99.2% of passage-specific interrupted savings. It cost .000036 on ordinary stories and paid for all lookups.

* [F575](llm-fundamentals/00575-recsa-defer/README.md) · Four retained .03840 of .04514 source-specific bits while making 123 versus 15,525 calls on ordinary TinyStories. The plays missed the extra cost test.

* [F576](llm-fundamentals/00576-recsa-secondvalue/README.md) · Visible retained 93.32% of Mix gains, beating random by .000847 bits per target. Address retained 93.38%. All missed 95% at 20.02% fewer hidden and 18.18% fewer output rows.

* [F577](llm-fundamentals/00577-recsa-damped/README.md) · Two-thirds protected Value saved .02546 bits per interrupted subword and cost .00016 intact. It retained 109.1% of the source advantage of protected Full at 26.89% of the exact reopening cache.

* [F578](llm-fundamentals/00578-recsa-pairstop/README.md) · Both kept every F571 decision at 64.64% of the pair storage, 23.36% of comparisons and 33.05% of logical traffic. Paired median lookup time fell 10.8% on one CPU thread.

* [F579](llm-fundamentals/00579-recsa-permute/README.md) · Four saved .01051 beyond removal versus .02413 Original, retaining 43.6% at immediate returns. It used 71 intact calls versus 11,704. Most lost gain came in the first 32 positions.

* [F580](llm-fundamentals/00580-recsa-firstprior/README.md) · Positive one-passage weights changed the size of losses, never which continuations lost. Visible went from 93.32% to 93.23% and Address from 93.38% to 93.67%.

* [F581](llm-fundamentals/00581-recsa-alarm/README.md) · The two-bit suffix detector kept 66.3% at 1,458 calls. A half-bit threshold reached 85.3% with 5,940 intact calls, twice the budget.

* [F582](llm-fundamentals/00582-recsa-changeprice/README.md) · Detect retained 82.98% at 2,339 of 11,704 intact calls. Peak retained 82.15% at 2,384. Their difference included zero and both missed the lower bound for 80% retention.

* [F583](llm-fundamentals/00583-recsa-paircost/README.md) · Half reproduced every F571 selection at 1.012 times Sample, 0.690 times Wide and 8.84 times Recent. A 10.8% pair lookup saving became 0.48% end to end.

* [F584](llm-fundamentals/00584-recsa-transfergate/README.md) · Detect retained 89.06% at 20.19% of the original intact lookups on a different shard. Peak kept 87.31% and Total 88.14%.

* [F585](llm-fundamentals/00585-recsa-changeclock/README.md) · Detect cut calls from 489 to 94 on 64 intact windows and saved 10.01% of total time. Peak kept 102 and saved 10.57%. Interrupted savings were 4.37% and 5.30%.

* [F586](llm-fundamentals/00586-recsa-period/README.md) · After full stops Detect kept 85.82% at 1,159 of 5,721 intact calls. Total kept 82.31%, Peak 70.41%. Detect missed the 80% lower bound by .000157 bits per token.

* [F587](llm-fundamentals/00587-recsa-bucket/README.md) · An eight-call reserve kept 86.15% at 21.89% of the original calls with one return in 16 jobs. It met the hard quarter limit throughout. More frequent returns cut retention to 70.57% or 54.39%.

* [F588](llm-fundamentals/00588-recsa-wholejoin/README.md) · Detect kept 74.26% at 24.04% of intact calls. Total kept 70.96%. Every source and return shared a story and the introduction stayed visible.

* [F589](llm-fundamentals/00589-recsa-topicjoin/README.md) · Shifting recent text to another story raised Detect’s source benefit by .036586 [.033367, .039539]. Prediction still cost .4178 more per token. Peak and Four passed. Detect was inconclusive on spending.
