# F363 · Can the same spelling point to two meanings?

[F358](../00358-subword-actions/README.md) found useful word groups
in averaged Paired keys. For one occurrence, subtracting a second
reading with the marker replaced helped more than using the whole
passage. Looking up the word in the input table still did better.
Now compare only passages with **exactly the same marker ID**.
Separate two senses of a noun from the easier possibility of
recovering its grammatical role. No training or closed exam.

## Lock the labels before scoring

Use two panels, each with eight single-subword markers. Read genuine
TinyStories windows from open shards 43–45. This reuses the F358 source
region. A vocabulary and cue count check preceded this plan. Marker IDs
may have occurred in training. Require positive training exposure.
No sentence from F358 can be a source. Exclude its selected documents.
Also exclude canonical matches in the 47 other shards and exact
natural and neutral 16-ID passages from F358 or the F257 stream,
F314 Eight and F327/F332 altered inputs. Require a distinct canonical
document and distinct frame once the marker is removed for every case.

For the **Sense** panel require a noun in both roles. The following
entries give the two acceptable uses. Keep the first eight eligible
contrasts in order. If a contrast lacks four complete sets, disclose
the failure and move down the list before any model scores. No
substitution once scoring begins.

| Spelling | First use | Second use |
|---|---|---|
| bow | tied ribbon or knot | weapon that fires arrows |
| wave | moving water | greeting or farewell gesture |
| match | game or contest | fire-lighting stick |
| trunk | main stem of a tree | elephant's nose |
| club | organized group | hitting implement, including a golf club |
| line | people waiting in order | drawn mark |
| crane | bird | lifting machine |
| ring | piece of jewelry | audible signal |
| ball | round play object | formal dance |
| spring | season | elastic mechanical object |
| star | celestial object | performer |
| nail | finger or toe covering | metal fastener |
| bark | outer layer of a tree | dog vocalization |

For the **Role** panel contrast noun and base-form verb uses of
brush, dance, dress, drink, fly, plant, run and watch. Use fish,
play, jump and light as ordered reserves under the same rule.
Some pairs also change meaning. Success here alone cannot establish
semantic grouping among nouns.

Require exactly one complete instance of the spelling, lowercase
with a leading space, at zero-based position 7 of a boundary-aligned
ASCII window. Replace it with the common single ID “turn” for the
masked reading. Exclude occurrences already containing that word.
Check exact token round trips for both forms. Natural syntax and
topical clues remain visible. No added category name, grammatical
tag, cue list or answer enters the model or similarity computation.

To make the manual check tractable, use surface cues and a bounded
pool of up to 64 candidates per tentative use. Lock the cue lists,
sampling order and pool code before inspection. Cues suggest examples.
Read each shortlisted passage itself before accepting its label.
Require the visible 16 IDs to support a single listed interpretation.
Reject ambiguous fragments, onomatopoeia, proper names for the marker,
unlisted meanings and cases requiring omitted context. Record the
reviewed choices, including rejections, and commit the annotations
before computing any embeddings. One researcher performs this
judgment. It is a curated contrast test, with no independent
annotation agreement or population prevalence estimate.

## Balance the comparisons

Construct four independent sets of four passages per word. Put
one example of each use on each side of each set. Within a set
require **no shared content stem across the two sides** after
removing the marker, using the existing F268 stop list and
stem expansions in `subword_holdout.stems`. Use deterministic
selection from the reviewed examples. Each of the four passages
queries the two on the opposite side. Score top-one use agreement
with half credit for ties within 1e-9. This gives 128 decisions per
panel, clustered into eight words and 32 sets. Chance is 50%.
Measure both directions and each word. Labels are available to
assemble the test and score the answer only. Use a random passage
order when encoding and check order invariance.

Open the same Copy, Unpaired and Paired models as F358. For each
of the stored message and projected search key compare

* **Natural**, the observed passage.
* **Context**, the same passage with the marker replaced.
* **Change**, the Natural vector minus the Context vector before
  centering, using a second reading and a known word position.

Center vectors across the 16 occurrences of each spelling, normalize
and rank by cosine. This is a transductive evaluation. No use label
enters centering. Include binary bags of token IDs on natural and
masked passages, the immediately preceding ID as a grammatical
shortcut, and the marker alone. Use identical comparisons throughout.
The marker alone is constant and must tie. The bags may retain
function words, punctuation and shared subword pieces despite the
stem restriction.

## Decide what the result establishes

The primary test is **Paired Natural key on Sense**. Require at
least 62.5% overall (16 more hits than chance), at least 55% in
each direction, six of eight words above chance, and five percentage
points over the strongest of Copy and Unpaired Natural keys,
the two bags, preceding ID and marker-only control. Require a
one-sided exact permutation probability at most .05 under the 256
ways to swap the two labels on one side of all sets of each word.
A point miss is negative. Meeting all point criteria but missing
the permutation check is inconclusive. Report Role separately with
the same tests. The margins ask for a material effect relative to
the 14–27 point changes in F358, on a different task.

A pass can reflect the context alone. Separately test whether
**Paired Change** passes the same requirements and beats Paired
Natural and Context and the two control Change keys by at least
five points. Report the same comparisons for stored messages.
These diagnostics cannot rescue the primary test. Even a selective
effect on this probe need not imply abstract word understanding.

Reproduce F358 natural vectors and reads on a fixed sample from
each panel and check its decisions. Confirm
individual edits and all exclusions. Detect a synthetic perfect
grouping, a destroyed assignment and constant ties. Check the
exact null, scoring boundaries and both directions. Require at
least 95% intact passages per panel and model for natural and
masked inputs. Treat failed setup, nonfinite vectors, inadequate
coverage, failed recovery or replay mismatch as inconclusive.
Save raw arrays, archived labels, per-case predictions and a local
readable example page. Reproduce the scores and independently audit
the sources and comparisons on CPU. Use up to eight CPU workers or
threads, 12 GB host RAM and brief 3090 inference capped at 10% of
device memory. Limit commands to 3,600 seconds and the study to
120 minutes.
